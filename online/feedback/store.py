"""
Durable, Multi-Tenant Storage Layer for User Feedback and Human Review Lifecycle.
"""

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import json
import logging
import os
import threading
from typing import Any, Dict, List, Optional

from .schemas import (
    FeedbackRecord,
    IssueType,
    ReviewRecord,
    ReviewSeverity,
    ReviewStatus,
)

logger = logging.getLogger(__name__)


class BaseFeedbackStore(ABC):
    """Abstract interface for storing and retrieving feedback and review records."""

    @abstractmethod
    def save_feedback(self, feedback: FeedbackRecord) -> FeedbackRecord:
        """Stores a new feedback record."""
        pass

    @abstractmethod
    def get_feedback(self, tenant_id: str, feedback_id: str) -> Optional[FeedbackRecord]:
        """Retrieves a single feedback record ensuring tenant scoping."""
        pass

    @abstractmethod
    def list_feedback(
        self,
        tenant_id: str,
        limit: int = 50,
        offset: int = 0,
        issue_type: Optional[str] = None,
        unreviewed_only: bool = False,
    ) -> List[FeedbackRecord]:
        """Lists feedback records for a tenant with optional filtering."""
        pass

    @abstractmethod
    def save_review(self, review: ReviewRecord) -> ReviewRecord:
        """Stores or updates a review record."""
        pass

    @abstractmethod
    def get_review(self, tenant_id: str, review_id: str) -> Optional[ReviewRecord]:
        """Retrieves a review record by review_id."""
        pass

    @abstractmethod
    def get_review_by_feedback(self, tenant_id: str, feedback_id: str) -> Optional[ReviewRecord]:
        """Retrieves a review record associated with a feedback_id."""
        pass

    @abstractmethod
    def list_reviews(
        self,
        tenant_id: str,
        status: Optional[ReviewStatus] = None,
        limit: int = 50,
    ) -> List[ReviewRecord]:
        """Lists reviews for a tenant with optional status filtering."""
        pass

    @abstractmethod
    def purge_expired(self, now_iso: Optional[str] = None) -> int:
        """Purges feedback records that have passed their retention expiry date."""
        pass

    @abstractmethod
    def export_accepted_evaluation_cases(self, tenant_id: str) -> List[Dict[str, Any]]:
        """Exports all accepted review records converted into standard EvaluationCases."""
        pass


class InMemoryFeedbackStore(BaseFeedbackStore):
    """
    Thread-safe in-memory store for development, testing, and isolated CI environments.
    """

    def __init__(self):
        self._lock = threading.RLock()
        # (tenant_id, feedback_id) -> FeedbackRecord
        self._feedback: Dict[str, FeedbackRecord] = {}
        # review_id -> ReviewRecord
        self._reviews: Dict[str, ReviewRecord] = {}
        # (tenant_id, feedback_id) -> review_id
        self._feedback_to_review: Dict[str, str] = {}

    def save_feedback(self, feedback: FeedbackRecord) -> FeedbackRecord:
        with self._lock:
            key = f"{feedback.tenant_id}:{feedback.feedback_id}"
            self._feedback[key] = feedback
            return feedback

    def get_feedback(self, tenant_id: str, feedback_id: str) -> Optional[FeedbackRecord]:
        with self._lock:
            key = f"{tenant_id}:{feedback_id}"
            fb = self._feedback.get(key)
            if fb and not fb.is_deleted:
                # Check retention expiry
                now_str = datetime.now(timezone.utc).isoformat()
                if fb.expires_at and fb.expires_at < now_str:
                    return None
                return fb
            return None

    def list_feedback(
        self,
        tenant_id: str,
        limit: int = 50,
        offset: int = 0,
        issue_type: Optional[str] = None,
        unreviewed_only: bool = False,
    ) -> List[FeedbackRecord]:
        with self._lock:
            now_str = datetime.now(timezone.utc).isoformat()
            results: List[FeedbackRecord] = []
            prefix = f"{tenant_id}:"

            for k, fb in self._feedback.items():
                if not k.startswith(prefix) or fb.is_deleted:
                    continue
                if fb.expires_at and fb.expires_at < now_str:
                    continue
                if issue_type and fb.issue_type and fb.issue_type.value != issue_type:
                    continue
                if unreviewed_only:
                    if k in self._feedback_to_review:
                        continue
                results.append(fb)

            # Sort descending by created_at
            results.sort(key=lambda x: x.created_at, reverse=True)
            return results[offset : offset + limit]

    def save_review(self, review: ReviewRecord) -> ReviewRecord:
        with self._lock:
            self._reviews[review.review_id] = review
            map_key = f"{review.tenant_id}:{review.feedback_id}"
            self._feedback_to_review[map_key] = review.review_id
            return review

    def get_review(self, tenant_id: str, review_id: str) -> Optional[ReviewRecord]:
        with self._lock:
            rev = self._reviews.get(review_id)
            if rev and rev.tenant_id == tenant_id:
                return rev
            return None

    def get_review_by_feedback(self, tenant_id: str, feedback_id: str) -> Optional[ReviewRecord]:
        with self._lock:
            map_key = f"{tenant_id}:{feedback_id}"
            rev_id = self._feedback_to_review.get(map_key)
            if rev_id:
                return self.get_review(tenant_id, rev_id)
            return None

    def list_reviews(
        self,
        tenant_id: str,
        status: Optional[ReviewStatus] = None,
        limit: int = 50,
    ) -> List[ReviewRecord]:
        with self._lock:
            results = [
                r for r in self._reviews.values()
                if r.tenant_id == tenant_id and (status is None or r.status == status)
            ]
            results.sort(key=lambda x: x.updated_at, reverse=True)
            return results[:limit]

    def purge_expired(self, now_iso: Optional[str] = None) -> int:
        with self._lock:
            cutoff = now_iso or datetime.now(timezone.utc).isoformat()
            purged = 0
            to_delete = []
            for k, fb in self._feedback.items():
                if fb.expires_at and fb.expires_at < cutoff:
                    to_delete.append(k)

            for k in to_delete:
                del self._feedback[k]
                purged += 1

            return purged

    def export_accepted_evaluation_cases(self, tenant_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            eval_cases: List[Dict[str, Any]] = []
            accepted_reviews = [
                r for r in self._reviews.values()
                if r.tenant_id == tenant_id and r.status == ReviewStatus.ACCEPTED_AS_EVAL_CASE
            ]

            for rev in accepted_reviews:
                fb = self.get_feedback(tenant_id, rev.feedback_id)
                if fb:
                    case = rev.to_evaluation_case(fb)
                    eval_cases.append(case.model_dump() if hasattr(case, "model_dump") else case)

            return eval_cases


class PostgresFeedbackStore(BaseFeedbackStore):
    """
    Production-grade PostgreSQL feedback and review store with multi-worker support.
    """

    def __init__(self, host=None, port=None, user=None, password=None, database=None):
        try:
            from core.config import get_config
            cfg = get_config().db
        except Exception:
            cfg = None

        self.host = host or (cfg.host if cfg else os.getenv("POSTGRES_HOST", "localhost"))
        self.port = int(port or (cfg.port if cfg else int(os.getenv("POSTGRES_PORT", 5432))))
        self.user = user or (cfg.user if cfg else os.getenv("POSTGRES_USER", "postgres"))
        self.password = password or (cfg.password if cfg else os.getenv("POSTGRES_PASSWORD", ""))
        self.database = database or (cfg.database if cfg else os.getenv("POSTGRES_DB", "Ragstore"))

    def _get_conn(self, tenant_id: Optional[str] = None, is_platform_admin: bool = False):
        import psycopg2
        conn = psycopg2.connect(
            host=self.host, port=self.port, user=self.user,
            password=self.password, dbname=self.database,
        )
        if tenant_id or is_platform_admin:
            try:
                with conn.cursor() as cur:
                    if tenant_id:
                        cur.execute("SELECT set_config('app.current_tenant', %s, false);", (str(tenant_id).strip(),))
                    if is_platform_admin:
                        cur.execute("SELECT set_config('app.is_platform_admin', 'true', false);")
                        cur.execute("SELECT set_config('app.is_admin', 'true', false);")
            except Exception as e:
                logger.warning(f"[FEEDBACK_STORE] Failed to set tenant RLS context: {e}")
        return conn

    def save_feedback(self, feedback: FeedbackRecord) -> FeedbackRecord:
        conn = self._get_conn(tenant_id=feedback.tenant_id)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO rag_user_feedback (
                        feedback_id, request_id, tenant_id, principal_id, rating, issue_type,
                        issue_description, query_sanitized, answer_snippet, pipeline_version,
                        model_version, prompt_version, corpus_version, index_configuration,
                        quality_state, retrieved_evidence_ids, citation_doc_ids, stage_latencies,
                        is_refusal, created_at, expires_at, is_deleted
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s::jsonb, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, %s, %s
                    )
                    ON CONFLICT (feedback_id) DO UPDATE SET
                        rating = EXCLUDED.rating,
                        issue_type = EXCLUDED.issue_type,
                        issue_description = EXCLUDED.issue_description;
                    """,
                    (
                        feedback.feedback_id, feedback.request_id, feedback.tenant_id, feedback.principal_id,
                        feedback.rating, feedback.issue_type.value if feedback.issue_type else None,
                        feedback.issue_description, feedback.query_sanitized, feedback.answer_snippet,
                        feedback.pipeline_version, feedback.model_version, feedback.prompt_version,
                        feedback.corpus_version, json.dumps(feedback.index_configuration),
                        feedback.quality_state, json.dumps(feedback.retrieved_evidence_ids),
                        json.dumps(feedback.citation_doc_ids), json.dumps(feedback.stage_latencies),
                        feedback.is_refusal, feedback.created_at, feedback.expires_at, feedback.is_deleted,
                    ),
                )
            conn.commit()
            return feedback
        finally:
            conn.close()

    def get_feedback(self, tenant_id: str, feedback_id: str) -> Optional[FeedbackRecord]:
        conn = self._get_conn(tenant_id=tenant_id)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT feedback_id, request_id, tenant_id, principal_id, rating, issue_type,
                           issue_description, query_sanitized, answer_snippet, pipeline_version,
                           model_version, prompt_version, corpus_version, index_configuration,
                           quality_state, retrieved_evidence_ids, citation_doc_ids, stage_latencies,
                           is_refusal, created_at, expires_at, is_deleted
                    FROM rag_user_feedback
                    WHERE tenant_id = %s AND feedback_id = %s AND is_deleted = FALSE
                      AND expires_at > CURRENT_TIMESTAMP;
                    """,
                    (tenant_id, feedback_id),
                )
                row = cur.fetchone()
                if not row:
                    return None
                return self._row_to_feedback(row)
        finally:
            conn.close()

    def list_feedback(
        self,
        tenant_id: str,
        limit: int = 50,
        offset: int = 0,
        issue_type: Optional[str] = None,
        unreviewed_only: bool = False,
    ) -> List[FeedbackRecord]:
        conn = self._get_conn(tenant_id=tenant_id)
        try:
            with conn.cursor() as cur:
                clauses = ["f.tenant_id = %s", "f.is_deleted = FALSE", "f.expires_at > CURRENT_TIMESTAMP"]
                params: List[Any] = [tenant_id]

                if issue_type:
                    clauses.append("f.issue_type = %s")
                    params.append(issue_type)

                join_clause = ""
                if unreviewed_only:
                    join_clause = "LEFT JOIN rag_feedback_reviews r ON f.feedback_id = r.feedback_id"
                    clauses.append("r.review_id IS NULL")

                sql = f"""
                    SELECT f.feedback_id, f.request_id, f.tenant_id, f.principal_id, f.rating, f.issue_type,
                           f.issue_description, f.query_sanitized, f.answer_snippet, f.pipeline_version,
                           f.model_version, f.prompt_version, f.corpus_version, f.index_configuration,
                           f.quality_state, f.retrieved_evidence_ids, f.citation_doc_ids, f.stage_latencies,
                           f.is_refusal, f.created_at, f.expires_at, f.is_deleted
                    FROM rag_user_feedback f
                    {join_clause}
                    WHERE {' AND '.join(clauses)}
                    ORDER BY f.created_at DESC
                    LIMIT %s OFFSET %s;
                """
                params.extend([limit, offset])
                cur.execute(sql, params)
                return [self._row_to_feedback(r) for r in cur.fetchall()]
        finally:
            conn.close()

    def save_review(self, review: ReviewRecord) -> ReviewRecord:
        conn = self._get_conn(tenant_id=review.tenant_id)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO rag_feedback_reviews (
                        review_id, feedback_id, tenant_id, status, severity, reviewer_id,
                        expected_answer_notes, expected_doc_ids, expected_chunk_ids,
                        expected_evidence, forbidden_doc_ids, expected_refusal,
                        target_query_category, review_notes, revisions, created_at, updated_at
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb,
                        %s::jsonb, %s::jsonb, %s, %s, %s, %s::jsonb, %s, %s
                    )
                    ON CONFLICT (review_id) DO UPDATE SET
                        status = EXCLUDED.status,
                        severity = EXCLUDED.severity,
                        reviewer_id = EXCLUDED.reviewer_id,
                        expected_answer_notes = EXCLUDED.expected_answer_notes,
                        expected_doc_ids = EXCLUDED.expected_doc_ids,
                        expected_chunk_ids = EXCLUDED.expected_chunk_ids,
                        expected_evidence = EXCLUDED.expected_evidence,
                        forbidden_doc_ids = EXCLUDED.forbidden_doc_ids,
                        expected_refusal = EXCLUDED.expected_refusal,
                        target_query_category = EXCLUDED.target_query_category,
                        review_notes = EXCLUDED.review_notes,
                        revisions = EXCLUDED.revisions,
                        updated_at = EXCLUDED.updated_at;
                    """,
                    (
                        review.review_id, review.feedback_id, review.tenant_id, review.status.value,
                        review.severity.value, review.reviewer_id, review.expected_answer_notes,
                        json.dumps(review.expected_doc_ids), json.dumps(review.expected_chunk_ids),
                        json.dumps(review.expected_evidence), json.dumps(review.forbidden_doc_ids),
                        review.expected_refusal, review.target_query_category, review.review_notes,
                        json.dumps(review.revisions), review.created_at, review.updated_at,
                    ),
                )
            conn.commit()
            return review
        finally:
            conn.close()

    def get_review(self, tenant_id: str, review_id: str) -> Optional[ReviewRecord]:
        conn = self._get_conn(tenant_id=tenant_id)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT review_id, feedback_id, tenant_id, status, severity, reviewer_id,
                           expected_answer_notes, expected_doc_ids, expected_chunk_ids,
                           expected_evidence, forbidden_doc_ids, expected_refusal,
                           target_query_category, review_notes, revisions, created_at, updated_at
                    FROM rag_feedback_reviews
                    WHERE tenant_id = %s AND review_id = %s;
                    """,
                    (tenant_id, review_id),
                )
                row = cur.fetchone()
                if not row:
                    return None
                return self._row_to_review(row)
        finally:
            conn.close()

    def get_review_by_feedback(self, tenant_id: str, feedback_id: str) -> Optional[ReviewRecord]:
        conn = self._get_conn(tenant_id=tenant_id)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT review_id, feedback_id, tenant_id, status, severity, reviewer_id,
                           expected_answer_notes, expected_doc_ids, expected_chunk_ids,
                           expected_evidence, forbidden_doc_ids, expected_refusal,
                           target_query_category, review_notes, revisions, created_at, updated_at
                    FROM rag_feedback_reviews
                    WHERE tenant_id = %s AND feedback_id = %s;
                    """,
                    (tenant_id, feedback_id),
                )
                row = cur.fetchone()
                if not row:
                    return None
                return self._row_to_review(row)
        finally:
            conn.close()

    def list_reviews(
        self,
        tenant_id: str,
        status: Optional[ReviewStatus] = None,
        limit: int = 50,
    ) -> List[ReviewRecord]:
        conn = self._get_conn(tenant_id=tenant_id)
        try:
            with conn.cursor() as cur:
                clauses = ["tenant_id = %s"]
                params: List[Any] = [tenant_id]
                if status:
                    clauses.append("status = %s")
                    params.append(status.value)

                sql = f"""
                    SELECT review_id, feedback_id, tenant_id, status, severity, reviewer_id,
                           expected_answer_notes, expected_doc_ids, expected_chunk_ids,
                           expected_evidence, forbidden_doc_ids, expected_refusal,
                           target_query_category, review_notes, revisions, created_at, updated_at
                    FROM rag_feedback_reviews
                    WHERE {' AND '.join(clauses)}
                    ORDER BY updated_at DESC
                    LIMIT %s;
                """
                params.append(limit)
                cur.execute(sql, params)
                return [self._row_to_review(r) for r in cur.fetchall()]
        finally:
            conn.close()

    def purge_expired(self, now_iso: Optional[str] = None) -> int:
        conn = self._get_conn(is_platform_admin=True)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM rag_user_feedback
                    WHERE expires_at < CURRENT_TIMESTAMP;
                    """
                )
                purged = cur.rowcount
            conn.commit()
            return purged
        finally:
            conn.close()

    def export_accepted_evaluation_cases(self, tenant_id: str) -> List[Dict[str, Any]]:
        reviews = self.list_reviews(tenant_id, status=ReviewStatus.ACCEPTED_AS_EVAL_CASE, limit=500)
        cases: List[Dict[str, Any]] = []
        for rev in reviews:
            fb = self.get_feedback(tenant_id, rev.feedback_id)
            if fb:
                case = rev.to_evaluation_case(fb)
                cases.append(case.model_dump() if hasattr(case, "model_dump") else case)
        return cases

    def _row_to_feedback(self, row) -> FeedbackRecord:
        return FeedbackRecord(
            feedback_id=str(row[0]),
            request_id=str(row[1]),
            tenant_id=str(row[2]),
            principal_id=row[3],
            rating=row[4],
            issue_type=IssueType(row[5]) if row[5] else None,
            issue_description=row[6],
            query_sanitized=row[7],
            answer_snippet=row[8],
            pipeline_version=row[9],
            model_version=row[10],
            prompt_version=row[11],
            corpus_version=row[12],
            index_configuration=row[13] if isinstance(row[13], dict) else {},
            quality_state=row[14],
            retrieved_evidence_ids=row[15] if isinstance(row[15], list) else [],
            citation_doc_ids=row[16] if isinstance(row[16], list) else [],
            stage_latencies=row[17] if isinstance(row[17], dict) else {},
            is_refusal=bool(row[18]),
            created_at=str(row[19]),
            expires_at=str(row[20]),
            is_deleted=bool(row[21]),
        )

    def _row_to_review(self, row) -> ReviewRecord:
        return ReviewRecord(
            review_id=str(row[0]),
            feedback_id=str(row[1]),
            tenant_id=str(row[2]),
            status=ReviewStatus(row[3]),
            severity=ReviewSeverity(row[4]),
            reviewer_id=str(row[5]),
            expected_answer_notes=row[6],
            expected_doc_ids=row[7] if isinstance(row[7], list) else [],
            expected_chunk_ids=row[8] if isinstance(row[8], list) else [],
            expected_evidence=row[9] if isinstance(row[9], list) else [],
            forbidden_doc_ids=row[10] if isinstance(row[10], list) else [],
            expected_refusal=bool(row[11]),
            target_query_category=row[12],
            review_notes=row[13],
            revisions=row[14] if isinstance(row[14], list) else [],
            created_at=str(row[15]),
            updated_at=str(row[16]),
        )


# Global singleton store instance
_FEEDBACK_STORE: Optional[BaseFeedbackStore] = None


def get_feedback_store() -> BaseFeedbackStore:
    """Returns the configured FeedbackStore singleton."""
    global _FEEDBACK_STORE
    if _FEEDBACK_STORE is None:
        backend = os.getenv("RAG_FEEDBACK_STORAGE_BACKEND", "memory").lower().strip()
        if backend == "postgres":
            try:
                _FEEDBACK_STORE = PostgresFeedbackStore()
            except Exception as err:
                logger.warning(f"[FEEDBACK_STORE] Could not initialize Postgres store: {err}. Falling back to memory.")
                _FEEDBACK_STORE = InMemoryFeedbackStore()
        else:
            _FEEDBACK_STORE = InMemoryFeedbackStore()
    return _FEEDBACK_STORE


def reset_feedback_store_for_tests(store: Optional[BaseFeedbackStore] = None):
    """Overrides or resets the global store for deterministic testing."""
    global _FEEDBACK_STORE
    _FEEDBACK_STORE = store or InMemoryFeedbackStore()
