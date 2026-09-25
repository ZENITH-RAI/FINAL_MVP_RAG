#!/usr/bin/env python3
"""
Operational Backup CLI for Enterprise Multi-Tenant RAG.
Delegates to core.deployment.BackupManager to avoid duplicate logic.
"""

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.deployment.backup import BackupManager, compute_file_sha256


def main():
    parser = argparse.ArgumentParser(description="Enterprise RAG Automated Backup CLI")
    parser.add_argument("--output-dir", default="./backups", help="Destination folder for backup tarballs")
    parser.add_argument("--no-artifacts", action="store_true", help="Exclude offline artifact stores")
    parser.add_argument("--db-host", default=None, help="PostgreSQL host override")
    parser.add_argument("--db-port", type=int, default=None, help="PostgreSQL port override")
    parser.add_argument("--db-user", default=None, help="PostgreSQL user override")
    parser.add_argument("--db-name", default=None, help="PostgreSQL database name override")
    parser.add_argument("--db-password", default=None, help="PostgreSQL password override")

    args = parser.parse_args()
    out_dir = Path(args.output_dir).resolve()

    mgr = BackupManager(repo_root=REPO_ROOT)
    archive_path = mgr.create_backup(
        output_dir=out_dir,
        include_artifacts=not args.no_artifacts,
        db_host=args.db_host,
        db_port=args.db_port,
        db_user=args.db_user,
        db_name=args.db_name,
        db_password=args.db_password,
    )

    print(f"\n[BACKUP SUCCESS] Verified archive created at: {archive_path}")
    print(f"Archive SHA-256: {compute_file_sha256(archive_path)}")


if __name__ == "__main__":
    main()
