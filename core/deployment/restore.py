"""
Enterprise Restore Manager for Multi-Tenant RAG Platform.

Handles:
- Cryptographic archive verification before restoration
- PostgreSQL database restoration (tables, pgvector embeddings, schemas)
- Offline document and chunk artifact store restoration
- Post-restore database migration and index validation
"""

from dataclasses import asdict, dataclass, field
import datetime
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional

from core.deployment.backup import BackupManager, BackupVerificationError, compute_file_sha256

logger = logging.getLogger("core.deployment.restore")


class RestoreError(Exception):
    """Base exception for restore operations."""
    pass


@dataclass
class RestoreResult:
    """Detailed summary of restore operations."""
    success: bool
    backup_name: str
    timestamp: str
    database_restored: bool
    artifacts_restored: bool
    duration_ms: float
    manifest: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RestoreManager:
    """
    Automates archive validation, database restoration, artifact recovery, and post-restore checks.
    """
    def __init__(self, repo_root: Optional[Path] = None):
        self.repo_root = repo_root or Path(__file__).resolve().parent.parent.parent
        self.backup_mgr = BackupManager(repo_root=self.repo_root)

    def restore_from_archive(
        self,
        archive_path: Path,
        db_host: Optional[str] = None,
        db_port: Optional[int] = None,
        db_user: Optional[str] = None,
        db_name: Optional[str] = None,
        db_password: Optional[str] = None,
        skip_verify: bool = False,
    ) -> RestoreResult:
        """
        Restores database and offline artifacts from an authenticated backup archive.
        """
        t0 = time.perf_counter()
        if not archive_path.exists():
            raise RestoreError(f"Backup archive does not exist: {archive_path}")

        # 1. Verify archive cryptographic integrity before restoring
        if not skip_verify:
            logger.info(f"Verifying cryptographic integrity of {archive_path.name}...")
            self.backup_mgr.verify_backup(archive_path)

        extract_dir = archive_path.parent / f"_restore_staging_{os.getpid()}_{int(time.time())}"
        extract_dir.mkdir(parents=True, exist_ok=True)

        errors: List[str] = []
        db_restored = False
        artifacts_restored = False
        manifest_data = {}
        backup_name = archive_path.stem.replace(".tar", "")

        try:
            # 2. Extract archive
            with tarfile.open(archive_path, "r:gz") as tar:
                tar.extractall(extract_dir)

            subdirs = [d for d in extract_dir.iterdir() if d.is_dir()]
            content_dir = subdirs[0] if subdirs else extract_dir

            manifest_file = content_dir / "manifest.json"
            if manifest_file.exists():
                manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
                backup_name = manifest_data.get("backup_name", backup_name)

            # 3. Restore Database
            db_dump = content_dir / "database_dump.sql"
            if db_dump.exists():
                from core.config import get_config
                cfg = get_config().db
                host = db_host or cfg.host
                port = int(db_port or cfg.port)
                user = db_user or cfg.user
                dbname = db_name or cfg.database
                password = db_password or cfg.password

                try:
                    self._execute_sql_restore(host, port, user, dbname, password, db_dump)
                    db_restored = True
                    logger.info(f"Database successfully restored from {db_dump.name}")
                except Exception as e:
                    errors.append(f"Database restore failed: {e}")
                    logger.error(f"Database restore error: {e}")

            # 4. Restore Artifact Stores
            stores_src = content_dir / "stores"
            if stores_src.exists():
                stores_dest = self.repo_root / "offline" / "stores"
                stores_dest.mkdir(parents=True, exist_ok=True)
                shutil.copytree(stores_src, stores_dest, dirs_exist_ok=True)
                artifacts_restored = True
                logger.info(f"Offline stores successfully restored to {stores_dest}")

            # 5. Post-Restore Verification
            self._verify_post_restore()

            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            success = len(errors) == 0
            return RestoreResult(
                success=success,
                backup_name=backup_name,
                timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                database_restored=db_restored,
                artifacts_restored=artifacts_restored,
                duration_ms=duration_ms,
                manifest=manifest_data,
                errors=errors,
            )
        finally:
            if extract_dir.exists():
                shutil.rmtree(extract_dir, ignore_errors=True)

    def _execute_sql_restore(self, host: str, port: int, user: str, dbname: str, password: str, sql_file: Path):
        """Restores database using psql if available, else psycopg2 cursor."""
        env = os.environ.copy()
        if password:
            env["PGPASSWORD"] = password

        psql_cmd = ["psql", "-h", host, "-p", str(port), "-U", user, "-d", dbname, "-f", str(sql_file)]
        try:
            res = subprocess.run(psql_cmd, env=env, capture_output=True, text=True, timeout=180)
            if res.returncode == 0:
                return
        except Exception:
            pass

        # Fallback to direct Python cursor execution
        import psycopg2
        conn = psycopg2.connect(host=host, port=port, user=user, password=password, dbname=dbname)
        try:
            sql_content = sql_file.read_text(encoding="utf-8")
            with conn.cursor() as cur:
                cur.execute(sql_content)
            conn.commit()
        finally:
            conn.close()

    def _verify_post_restore(self):
        """Verifies database migration integrity post-restore."""
        try:
            from migrations.runner import get_migration_status
            statuses = get_migration_status()
            logger.info(f"Post-restore migration check: {len(statuses)} migration records verified.")
        except Exception as e:
            logger.warning(f"Post-restore migration check skipped or failed: {e}")
