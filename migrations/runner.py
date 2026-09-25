"""
Versioned Database Migration Runner for Enterprise Multi-Tenant RAG.
Manages schema evolution, SHA-256 checksum integrity, up/down migrations,
and automated deployment verification.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("rag.migrations")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

MIGRATIONS_DIR = Path(__file__).resolve().parent


class MigrationError(Exception):
    """Base error for database migration operations."""
    pass


class ChecksumMismatchError(MigrationError):
    """Raised when an applied migration's checksum does not match the file on disk."""
    pass


@dataclass
class MigrationFile:
    version: str
    name: str
    up_path: Path
    down_path: Optional[Path]
    checksum: str


@dataclass
class MigrationStatus:
    version: str
    name: str
    applied: bool
    applied_at: Optional[datetime] = None
    checksum_valid: bool = True
    disk_checksum: str = ""
    db_checksum: Optional[str] = None


def compute_checksum(filepath: Path) -> str:
    """Computes SHA-256 hash of a file's content (normalized line endings)."""
    content = filepath.read_bytes()
    # Normalize CRLF to LF so checksums remain identical across Windows and Linux
    normalized = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(normalized).hexdigest()


def discover_migrations(migrations_dir: Optional[Path] = None) -> List[MigrationFile]:
    """Discovers and sorts all versioned migration scripts in the directory."""
    target_dir = migrations_dir or MIGRATIONS_DIR
    files = list(target_dir.glob("*.sql"))

    up_files: Dict[str, Path] = {}
    down_files: Dict[str, Path] = {}

    for f in files:
        if f.name.endswith(".down.sql"):
            prefix = f.name[:-9]
            down_files[prefix] = f
        else:
            prefix = f.name[:-4]
            up_files[prefix] = f

    migrations: List[MigrationFile] = []
    for prefix in sorted(up_files.keys()):
        parts = prefix.split("_", 1)
        version = parts[0]
        name = parts[1] if len(parts) > 1 else prefix
        up_path = up_files[prefix]
        down_path = down_files.get(prefix)
        checksum = compute_checksum(up_path)

        migrations.append(
            MigrationFile(
                version=version,
                name=name,
                up_path=up_path,
                down_path=down_path,
                checksum=checksum,
            )
        )

    return migrations


def get_db_connection(
    host: Optional[str] = None,
    port: Optional[int] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    dbname: Optional[str] = None,
):
    """Returns a psycopg2 database connection with environment fallback."""
    import psycopg2

    # Check for core.config or env variables
    try:
        from core.config import get_config
        cfg = get_config().db
    except Exception:
        cfg = None

    db_host = host or (cfg.host if cfg else os.getenv("DB_HOST", os.getenv("POSTGRES_HOST", "localhost")))
    db_port = int(port or (cfg.port if cfg else int(os.getenv("DB_PORT", os.getenv("POSTGRES_PORT", 5432)))))
    db_user = user or (cfg.user if cfg else os.getenv("DB_USER", os.getenv("POSTGRES_USER", "postgres")))
    db_pass = password or (cfg.password if cfg else os.getenv("DB_PASSWORD", os.getenv("POSTGRES_PASSWORD", "postgres")))
    db_name = dbname or (cfg.database if cfg else os.getenv("DB_NAME", os.getenv("POSTGRES_DB", "Ragstore")))

    return psycopg2.connect(
        host=db_host,
        port=db_port,
        user=db_user,
        password=db_pass,
        dbname=db_name,
        connect_timeout=10,
    )


def ensure_migration_table(conn) -> None:
    """Ensures schema_migrations table exists to track applied versions."""
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version VARCHAR(64) PRIMARY KEY,
                name VARCHAR(256) NOT NULL,
                checksum VARCHAR(64) NOT NULL,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
    conn.commit()


def get_applied_migrations(conn) -> Dict[str, Dict[str, Any]]:
    """Returns map of version -> {name, checksum, applied_at} from database."""
    ensure_migration_table(conn)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT version, name, checksum, applied_at FROM schema_migrations ORDER BY version ASC;"
        )
        rows = cur.fetchall()

    return {
        r[0]: {
            "version": r[0],
            "name": r[1],
            "checksum": r[2],
            "applied_at": r[3],
        }
        for r in rows
    }


def get_migration_status(conn=None) -> List[MigrationStatus]:
    """Audits current migrations on disk against the database."""
    owns_conn = False
    if conn is None:
        conn = get_db_connection()
        owns_conn = True

    try:
        applied = get_applied_migrations(conn)
        available = discover_migrations()

        statuses: List[MigrationStatus] = []
        for mig in available:
            if mig.version in applied:
                db_record = applied[mig.version]
                is_valid = (db_record["checksum"] == mig.checksum)
                statuses.append(
                    MigrationStatus(
                        version=mig.version,
                        name=mig.name,
                        applied=True,
                        applied_at=db_record["applied_at"],
                        checksum_valid=is_valid,
                        disk_checksum=mig.checksum,
                        db_checksum=db_record["checksum"],
                    )
                )
            else:
                statuses.append(
                    MigrationStatus(
                        version=mig.version,
                        name=mig.name,
                        applied=False,
                        checksum_valid=True,
                        disk_checksum=mig.checksum,
                        db_checksum=None,
                    )
                )
        return statuses
    finally:
        if owns_conn:
            conn.close()


def apply_migrations(conn=None, target_version: Optional[str] = None) -> List[str]:
    """
    Applies all pending migrations up to target_version.
    Verifies checksums of previously applied migrations before executing new ones.
    Returns list of newly applied versions.
    """
    owns_conn = False
    if conn is None:
        conn = get_db_connection()
        owns_conn = True

    try:
        ensure_migration_table(conn)
        applied = get_applied_migrations(conn)
        available = discover_migrations()

        # Integrity Check: verify existing applied migrations have not been tampered with
        for mig in available:
            if mig.version in applied:
                db_checksum = applied[mig.version]["checksum"]
                if db_checksum != mig.checksum:
                    raise ChecksumMismatchError(
                        f"Checksum mismatch for migration {mig.version}_{mig.name}! "
                        f"Database recorded: {db_checksum}, disk file has: {mig.checksum}. "
                        "Do not edit applied migration files. Create a new versioned migration instead."
                    )

        applied_versions: List[str] = []
        for mig in available:
            if mig.version in applied:
                continue

            if target_version and mig.version > target_version:
                break

            logger.info(f"Applying migration {mig.version}_{mig.name}...")
            sql_script = mig.up_path.read_text(encoding="utf-8")

            with conn.cursor() as cur:
                # Execute migration SQL script
                cur.execute(sql_script)
                # Record migration metadata
                cur.execute(
                    """
                    INSERT INTO schema_migrations (version, name, checksum, applied_at)
                    VALUES (%s, %s, %s, CURRENT_TIMESTAMP);
                    """,
                    (mig.version, mig.name, mig.checksum),
                )
            conn.commit()
            logger.info(f"[SUCCESS] Applied migration {mig.version}_{mig.name}")
            applied_versions.append(mig.version)

        return applied_versions
    except Exception as e:
        conn.rollback()
        logger.error(f"Migration failed: {e}")
        raise
    finally:
        if owns_conn:
            conn.close()


def rollback_migrations(conn=None, steps: int = 1, target_version: Optional[str] = None) -> List[str]:
    """
    Rolls back the latest applied migration(s).
    Returns list of rolled back versions.
    """
    owns_conn = False
    if conn is None:
        conn = get_db_connection()
        owns_conn = True

    try:
        applied = get_applied_migrations(conn)
        available = {m.version: m for m in discover_migrations()}

        applied_versions = sorted(applied.keys(), reverse=True)
        if not applied_versions:
            logger.info("No migrations are currently applied. Nothing to rollback.")
            return []

        rolled_back: List[str] = []
        count = 0

        for ver in applied_versions:
            if target_version and ver <= target_version:
                break
            if count >= steps and not target_version:
                break

            mig = available.get(ver)
            if not mig or not mig.down_path or not mig.down_path.exists():
                raise MigrationError(
                    f"Cannot rollback migration {ver}: Missing down script ({mig.down_path if mig else 'None'})"
                )

            logger.info(f"Rolling back migration {mig.version}_{mig.name}...")
            down_sql = mig.down_path.read_text(encoding="utf-8")

            with conn.cursor() as cur:
                cur.execute(down_sql)
                cur.execute("DELETE FROM schema_migrations WHERE version = %s;", (ver,))
            conn.commit()
            logger.info(f"[SUCCESS] Rolled back migration {mig.version}_{mig.name}")
            rolled_back.append(ver)
            count += 1

        return rolled_back
    except Exception as e:
        conn.rollback()
        logger.error(f"Rollback failed: {e}")
        raise
    finally:
        if owns_conn:
            conn.close()


def run_migrations(auto_migrate_env_var: str = "AUTO_MIGRATE") -> bool:
    """
    Utility invoked by application services or pipelines.
    If AUTO_MIGRATE is true (or if explicitly invoked), applies pending migrations.
    """
    val = os.getenv(auto_migrate_env_var, "false").lower()
    if val in ("true", "1", "yes"):
        logger.info(f"{auto_migrate_env_var} is enabled. Applying pending database migrations...")
        try:
            applied = apply_migrations()
            if applied:
                logger.info(f"Successfully applied {len(applied)} migrations: {applied}")
            else:
                logger.info("Database schema is up to date.")
            return True
        except Exception as e:
            logger.error(f"Automatic migration failed: {e}")
            raise
    return False


def main():
    parser = argparse.ArgumentParser(description="RAG Database Migration Runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # status
    subparsers.add_parser("status", help="Show migration status")

    # apply
    apply_parser = subparsers.add_parser("apply", help="Apply pending migrations")
    apply_parser.add_argument("--target", help="Target version to migrate up to")

    # rollback
    rb_parser = subparsers.add_parser("rollback", help="Roll back migrations")
    rb_parser.add_argument("--steps", type=int, default=1, help="Number of migrations to roll back")
    rb_parser.add_argument("--target", help="Target version to roll back down to")

    # verify
    subparsers.add_parser("verify", help="Verify checksum integrity of applied migrations")

    args = parser.parse_args()

    try:
        if args.command == "status":
            statuses = get_migration_status()
            print("\n=== RAG Database Migration Status ===")
            print(f"{'Version':<10} {'Name':<35} {'Applied':<10} {'Checksum Valid':<16} {'Applied At'}")
            print("-" * 90)
            for s in statuses:
                applied_str = "YES" if s.applied else "NO"
                valid_str = "YES" if s.checksum_valid else "MISMATCH!"
                dt_str = s.applied_at.strftime("%Y-%m-%d %H:%M:%S") if s.applied_at else "-"
                print(f"{s.version:<10} {s.name:<35} {applied_str:<10} {valid_str:<16} {dt_str}")
            print("-" * 90)

        elif args.command == "apply":
            applied = apply_migrations(target_version=args.target)
            if applied:
                print(f"[SUCCESS] Applied {len(applied)} migration(s): {', '.join(applied)}")
            else:
                print("[INFO] Database schema is already up to date.")

        elif args.command == "rollback":
            rolled_back = rollback_migrations(steps=args.steps, target_version=args.target)
            if rolled_back:
                print(f"[SUCCESS] Rolled back {len(rolled_back)} migration(s): {', '.join(rolled_back)}")
            else:
                print("[INFO] No migrations to roll back.")

        elif args.command == "verify":
            statuses = get_migration_status()
            unapplied = [s for s in statuses if not s.applied]
            mismatches = [s for s in statuses if s.applied and not s.checksum_valid]
            if mismatches:
                print(f"[ERROR] Found {len(mismatches)} checksum mismatch(es):")
                for m in mismatches:
                    print(f"  - {m.version}_{m.name}: DB={m.db_checksum} Disk={m.disk_checksum}")
                sys.exit(1)
            if unapplied:
                print(f"[WARNING] Database has {len(unapplied)} pending unapplied migration(s):")
                for u in unapplied:
                    print(f"  - {u.version}_{u.name}")
                sys.exit(2)
            print("[SUCCESS] All migrations are applied and checksums match disk.")

    except Exception as exc:
        print(f"[ERROR] Migration operation failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
