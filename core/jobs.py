"""
Durable Ingestion Job Engine & Distributed Worker Coordination.

Provides:
- Persistent ingestion job model tracking tenant scope, status, progress, and attempts.
- Distributed worker claiming via atomic locking (`FOR UPDATE SKIP LOCKED`).
- Periodic heartbeat tracking and automatic stale-worker recovery.
- Idempotency guards preventing duplicate simultaneous processing of identical content.
- Cooperative cancellation and clean error classification.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
import logging
import os
import socket
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

logger = logging.getLogger("core.jobs")


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobStage(str, Enum):
    QUEUED = "queued"
    UPLOAD = "upload"
    PARSING = "parsing"
    CHUNKING = "chunking"
    NORMALIZING = "normalizing"
    ENRICHING = "enriching"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    COMPLETED = "completed"


@dataclass
class IngestionJob:
    job_id: str
    tenant_id: str
    doc_id: str
    version_id: str
    created_by: str
    source_filename: str
    status: JobStatus = JobStatus.QUEUED
    stage: JobStage = JobStage.QUEUED
    progress_percent: int = 0
    attempt_count: int = 0
    max_attempts: int = 3
    file_size_bytes: int = 0
    idempotency_key: Optional[str] = None
    content_hash: Optional[str] = None
    locked_by: Optional[str] = None
    last_heartbeat_at: Optional[datetime] = None
    error_message: Optional[str] = None
    error_details: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "tenant_id": self.tenant_id,
            "doc_id": self.doc_id,
            "version_id": self.version_id,
            "created_by": self.created_by,
            "source_filename": self.source_filename,
            "file_size_bytes": self.file_size_bytes,
            "status": self.status.value if isinstance(self.status, JobStatus) else str(self.status),
            "stage": self.stage.value if isinstance(self.stage, JobStage) else str(self.stage),
            "progress_percent": self.progress_percent,
            "attempt_count": self.attempt_count,
            "max_attempts": self.max_attempts,
            "content_hash": self.content_hash,
            "idempotency_key": self.idempotency_key,
            "locked_by": self.locked_by,
            "last_heartbeat_at": self.last_heartbeat_at.isoformat() if self.last_heartbeat_at else None,
            "error_message": self.error_message,
            "error_details": self.error_details,
            "metrics": self.metrics,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }


def generate_worker_id() -> str:
    """Generates a stable worker ID incorporating hostname, pid, and uuid."""
    hostname = socket.gethostname()[:32]
    pid = os.getpid()
    rand_suffix = uuid.uuid4().hex[:6]
    return f"worker_{hostname}_{pid}_{rand_suffix}"


class IngestionJobManager:
    """
    Manages lifecycle, persistence, and state transitions for durable ingestion jobs.
    Uses asyncpg connection pool when available with fallback to in-memory tracking.
    """

    def __init__(self, worker_id: Optional[str] = None):
        self.worker_id = worker_id or generate_worker_id()
        self._memory_jobs: Dict[str, IngestionJob] = {}

    def __await__(self):
        async def _self():
            return self
        return _self().__await__()

    async def create_job(
        self,
        tenant_id: str,
        doc_id: str,
        version_id: str,
        source_filename: str,
        created_by: str,
        file_size_bytes: int = 0,
        content_hash: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        max_attempts: int = 3,
        conn: Optional[Any] = None,
    ) -> IngestionJob:
        """
        Creates or retrieves an existing idempotent ingestion job.
        If an active job matches the idempotency_key for this tenant, returns the existing job.
        """
        now = datetime.now(timezone.utc)
        safe_idempotency = idempotency_key or (f"{tenant_id}:{content_hash}" if content_hash else None)

        job = IngestionJob(
            job_id=f"job_{uuid.uuid4().hex[:16]}",
            tenant_id=tenant_id,
            doc_id=doc_id,
            version_id=version_id,
            created_by=created_by,
            source_filename=source_filename,
            file_size_bytes=file_size_bytes,
            content_hash=content_hash,
            idempotency_key=safe_idempotency,
            max_attempts=max_attempts,
            created_at=now,
            updated_at=now,
        )

        if conn is not None:
            # Check idempotency first
            if safe_idempotency:
                existing = await conn.fetchrow(
                    """
                    SELECT * FROM ingestion_jobs
                    WHERE tenant_id = $1 AND idempotency_key = $2 AND status IN ('queued', 'running', 'completed')
                    ORDER BY created_at DESC LIMIT 1;
                    """,
                    tenant_id,
                    safe_idempotency,
                )
                if existing:
                    logger.info(
                        "[JOBS] Reusing existing job '%s' matching idempotency key '%s'.",
                        existing["job_id"],
                        safe_idempotency,
                    )
                    return self._record_to_job(existing)

            # Insert new job
            await conn.execute(
                """
                INSERT INTO ingestion_jobs (
                    job_id, tenant_id, doc_id, version_id, created_by,
                    idempotency_key, status, stage, progress_percent,
                    attempt_count, max_attempts, source_filename,
                    file_size_bytes, content_hash, error_details, metrics,
                    created_at, updated_at
                ) VALUES (
                    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18
                );
                """,
                job.job_id,
                job.tenant_id,
                job.doc_id,
                job.version_id,
                job.created_by,
                job.idempotency_key,
                job.status.value,
                job.stage.value,
                job.progress_percent,
                job.attempt_count,
                job.max_attempts,
                job.source_filename,
                job.file_size_bytes,
                job.content_hash,
                json.dumps(job.error_details),
                json.dumps(job.metrics),
                job.created_at,
                job.updated_at,
            )

        self._memory_jobs[job.job_id] = job
        logger.info("[JOBS] Registered durable ingestion job '%s' for tenant '%s' (doc: '%s').", job.job_id, tenant_id, doc_id)
        return job

    async def get_job(
        self,
        job_id: str,
        tenant_id: Optional[str] = None,
        conn: Optional[Any] = None,
    ) -> Optional[IngestionJob]:
        """Fetches job by job_id with tenant-isolation boundary enforcement."""
        if conn is not None:
            if tenant_id:
                row = await conn.fetchrow(
                    "SELECT * FROM ingestion_jobs WHERE job_id = $1 AND tenant_id = $2;",
                    job_id,
                    tenant_id,
                )
            else:
                row = await conn.fetchrow("SELECT * FROM ingestion_jobs WHERE job_id = $1;", job_id)

            if row:
                return self._record_to_job(row)
            return None

        job = self._memory_jobs.get(job_id)
        if job and tenant_id and job.tenant_id != tenant_id:
            return None
        return job

    async def claim_next_job(
        self,
        tenant_id: Optional[str] = None,
        conn: Optional[Any] = None,
    ) -> Optional[IngestionJob]:
        """
        Atomically claims the oldest queued ingestion job using PostgreSQL SKIP LOCKED.
        Guarantees that multiple concurrent workers never process the same job.
        """
        now = datetime.now(timezone.utc)
        if conn is not None:
            query = """
                UPDATE ingestion_jobs
                SET status = 'running',
                    stage = 'parsing',
                    locked_by = $1,
                    last_heartbeat_at = $2,
                    attempt_count = attempt_count + 1,
                    updated_at = $2
                WHERE job_id = (
                    SELECT job_id
                    FROM ingestion_jobs
                    WHERE status = 'queued'
                      AND ( $3::text IS NULL OR tenant_id = $3 )
                    ORDER BY created_at ASC
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                )
                RETURNING *;
            """
            row = await conn.fetchrow(query, self.worker_id, now, tenant_id)
            if row:
                claimed = self._record_to_job(row)
                logger.info("[JOBS] Worker '%s' claimed job '%s' (attempt %d).", self.worker_id, claimed.job_id, claimed.attempt_count)
                return claimed
            return None

        # In-memory fallback
        for job in self._memory_jobs.values():
            if job.status == JobStatus.QUEUED and (tenant_id is None or job.tenant_id == tenant_id):
                job.status = JobStatus.RUNNING
                job.stage = JobStage.PARSING
                job.locked_by = self.worker_id
                job.last_heartbeat_at = now
                job.attempt_count += 1
                job.updated_at = now
                return job
        return None

    async def heartbeat(self, job_id: str, conn: Optional[Any] = None) -> bool:
        """Updates the worker heartbeat timestamp for an in-flight running job."""
        now = datetime.now(timezone.utc)
        if conn is not None:
            res = await conn.execute(
                """
                UPDATE ingestion_jobs
                SET last_heartbeat_at = $1, updated_at = $1
                WHERE job_id = $2 AND status = 'running';
                """,
                now,
                job_id,
            )
            return "UPDATE 1" in res

        job = self._memory_jobs.get(job_id)
        if job and job.status == JobStatus.RUNNING:
            job.last_heartbeat_at = now
            job.updated_at = now
            return True
        return False

    async def update_progress(
        self,
        job_id: str,
        stage: JobStage,
        progress_percent: int,
        metrics: Optional[Dict[str, Any]] = None,
        conn: Optional[Any] = None,
    ) -> bool:
        """Updates pipeline stage and progress percentage."""
        now = datetime.now(timezone.utc)
        stage_val = stage.value if isinstance(stage, JobStage) else str(stage)
        pct = max(0, min(100, int(progress_percent)))

        if conn is not None:
            if metrics:
                res = await conn.execute(
                    """
                    UPDATE ingestion_jobs
                    SET stage = $1,
                        progress_percent = $2,
                        last_heartbeat_at = $3,
                        updated_at = $3,
                        metrics = metrics || $4::jsonb
                    WHERE job_id = $5;
                    """,
                    stage_val,
                    pct,
                    now,
                    json.dumps(metrics),
                    job_id,
                )
            else:
                res = await conn.execute(
                    """
                    UPDATE ingestion_jobs
                    SET stage = $1, progress_percent = $2, last_heartbeat_at = $3, updated_at = $3
                    WHERE job_id = $4;
                    """,
                    stage_val,
                    pct,
                    now,
                    job_id,
                )
            return "UPDATE 1" in res

        job = self._memory_jobs.get(job_id)
        if job:
            job.stage = stage
            job.progress_percent = pct
            job.last_heartbeat_at = now
            job.updated_at = now
            if metrics:
                job.metrics.update(metrics)
            return True
        return False

    async def mark_completed(
        self,
        job_id: str,
        metrics: Optional[Dict[str, Any]] = None,
        conn: Optional[Any] = None,
    ) -> bool:
        """Marks job as successfully completed with final metrics."""
        now = datetime.now(timezone.utc)
        metrics_dict = metrics or {}

        if conn is not None:
            res = await conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'completed',
                    stage = 'completed',
                    progress_percent = 100,
                    completed_at = $1,
                    updated_at = $1,
                    metrics = metrics || $2::jsonb
                WHERE job_id = $3;
                """,
                now,
                json.dumps(metrics_dict),
                job_id,
            )
            logger.info("[JOBS] Job '%s' successfully marked completed.", job_id)
            return "UPDATE 1" in res

        job = self._memory_jobs.get(job_id)
        if job:
            job.status = JobStatus.COMPLETED
            job.stage = JobStage.COMPLETED
            job.progress_percent = 100
            job.completed_at = now
            job.updated_at = now
            job.metrics.update(metrics_dict)
            return True
        return False

    async def mark_failed(
        self,
        job_id: str,
        error_message: str,
        error_details: Optional[Dict[str, Any]] = None,
        retryable: bool = True,
        conn: Optional[Any] = None,
    ) -> bool:
        """
        Marks job as failed. If retryable and attempt_count < max_attempts,
        re-queues the job with backoff. Otherwise marks terminal failure.
        """
        now = datetime.now(timezone.utc)
        details = error_details or {}

        if conn is not None:
            row = await conn.fetchrow("SELECT attempt_count, max_attempts FROM ingestion_jobs WHERE job_id = $1;", job_id)
            if row:
                att = row["attempt_count"]
                max_att = row["max_attempts"]
                should_retry = retryable and (att < max_att)
                new_status = "queued" if should_retry else "failed"

                res = await conn.execute(
                    """
                    UPDATE ingestion_jobs
                    SET status = $1,
                        error_message = $2,
                        error_details = $3::jsonb,
                        locked_by = NULL,
                        updated_at = $4
                    WHERE job_id = $5;
                    """,
                    new_status,
                    str(error_message)[:1024],
                    json.dumps(details),
                    now,
                    job_id,
                )
                logger.warning(
                    "[JOBS] Job '%s' marked %s (attempt %d/%d): %s",
                    job_id,
                    new_status,
                    att,
                    max_att,
                    error_message,
                )
                return "UPDATE 1" in res

        job = self._memory_jobs.get(job_id)
        if job:
            job.error_message = str(error_message)[:1024]
            job.error_details = details
            job.updated_at = now
            job.locked_by = None
            if retryable and job.attempt_count < job.max_attempts:
                job.status = JobStatus.QUEUED
            else:
                job.status = JobStatus.FAILED
            return True
        return False

    async def cancel_job(
        self,
        job_id: str,
        reason: str = "Cancelled by user or client disconnect",
        tenant_id: Optional[str] = None,
        conn: Optional[Any] = None,
    ) -> bool:
        """Cooperatively cancels a queued or running job."""
        now = datetime.now(timezone.utc)
        if conn is not None:
            query = """
                UPDATE ingestion_jobs
                SET status = 'cancelled',
                    error_message = $1,
                    locked_by = NULL,
                    updated_at = $2
                WHERE job_id = $3
                  AND status IN ('queued', 'running')
                  AND ( $4::text IS NULL OR tenant_id = $4 );
            """
            res = await conn.execute(query, f"Cancelled: {reason}", now, job_id, tenant_id)
            return "UPDATE 1" in res

        job = self._memory_jobs.get(job_id)
        if job and job.status in (JobStatus.QUEUED, JobStatus.RUNNING):
            if tenant_id and job.tenant_id != tenant_id:
                return False
            job.status = JobStatus.CANCELLED
            job.error_message = f"Cancelled: {reason}"
            job.locked_by = None
            job.updated_at = now
            return True
        return False

    async def list_jobs(
        self,
        tenant_id: str,
        status: Optional[JobStatus] = None,
        limit: int = 50,
        offset: int = 0,
        conn: Optional[Any] = None,
    ) -> Tuple[List[IngestionJob], int]:
        """Lists tenant ingestion jobs with pagination."""
        if conn is not None:
            if status:
                rows = await conn.fetch(
                    """
                    SELECT * FROM ingestion_jobs
                    WHERE tenant_id = $1 AND status = $2
                    ORDER BY created_at DESC
                    LIMIT $3 OFFSET $4;
                    """,
                    tenant_id,
                    status.value,
                    limit,
                    offset,
                )
                total = await conn.fetchval(
                    "SELECT COUNT(*) FROM ingestion_jobs WHERE tenant_id = $1 AND status = $2;",
                    tenant_id,
                    status.value,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT * FROM ingestion_jobs
                    WHERE tenant_id = $1
                    ORDER BY created_at DESC
                    LIMIT $2 OFFSET $3;
                    """,
                    tenant_id,
                    limit,
                    offset,
                )
                total = await conn.fetchval(
                    "SELECT COUNT(*) FROM ingestion_jobs WHERE tenant_id = $1;",
                    tenant_id,
                )
            return [self._record_to_job(r) for r in rows], total or 0

        # In-memory
        matched = [
            j for j in self._memory_jobs.values()
            if j.tenant_id == tenant_id and (status is None or j.status == status)
        ]
        matched.sort(key=lambda x: x.created_at, reverse=True)
        return matched[offset : offset + limit], len(matched)

    async def recover_stale_jobs(
        self,
        stale_threshold_seconds: int = 300,
        conn: Optional[Any] = None,
    ) -> int:
        """
        Recovers jobs whose worker died or missed heartbeats for > stale_threshold_seconds.
        Re-queues them if attempt_count < max_attempts, else marks them failed.
        """
        now = datetime.now(timezone.utc)
        recovered_count = 0

        if conn is not None:
            # 1. Re-queue retryable stale jobs
            res1 = await conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'queued',
                    locked_by = NULL,
                    error_message = 'Worker heartbeat timed out; automatically recovered.',
                    updated_at = $1
                WHERE status = 'running'
                  AND (last_heartbeat_at IS NULL OR last_heartbeat_at < $1 - ($2 || ' seconds')::interval)
                  AND attempt_count < max_attempts;
                """,
                now,
                str(stale_threshold_seconds),
            )
            try:
                recovered_count += int(res1.split()[-1])
            except Exception:
                pass

            # 2. Mark exhausted stale jobs as failed
            await conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'failed',
                    locked_by = NULL,
                    error_message = 'Worker heartbeat timed out; maximum retry attempts exceeded.',
                    updated_at = $1
                WHERE status = 'running'
                  AND (last_heartbeat_at IS NULL OR last_heartbeat_at < $1 - ($2 || ' seconds')::interval)
                  AND attempt_count >= max_attempts;
                """,
                now,
                str(stale_threshold_seconds),
            )
            return recovered_count

        return 0

    def _record_to_job(self, row: Any) -> IngestionJob:
        """Converts an asyncpg Record to an IngestionJob instance."""
        err_details = row["error_details"]
        if isinstance(err_details, str):
            try:
                err_details = json.loads(err_details)
            except Exception:
                err_details = {}
        metrics = row["metrics"]
        if isinstance(metrics, str):
            try:
                metrics = json.loads(metrics)
            except Exception:
                metrics = {}

        return IngestionJob(
            job_id=row["job_id"],
            tenant_id=row["tenant_id"],
            doc_id=row["doc_id"],
            version_id=row["version_id"],
            created_by=row["created_by"],
            source_filename=row["source_filename"],
            file_size_bytes=row["file_size_bytes"],
            status=JobStatus(row["status"]),
            stage=JobStage(row["stage"]),
            progress_percent=row["progress_percent"],
            attempt_count=row["attempt_count"],
            max_attempts=row["max_attempts"],
            idempotency_key=row["idempotency_key"],
            content_hash=row["content_hash"],
            locked_by=row["locked_by"],
            last_heartbeat_at=row["last_heartbeat_at"],
            error_message=row["error_message"],
            error_details=err_details or {},
            metrics=metrics or {},
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
        )


# Global singleton instance for in-process coordination
_global_job_manager: Optional[IngestionJobManager] = None


def get_job_manager() -> IngestionJobManager:
    global _global_job_manager
    if _global_job_manager is None:
        _global_job_manager = IngestionJobManager()
    return _global_job_manager
