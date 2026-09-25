#!/usr/bin/env python3
"""
Operational Restore CLI for Enterprise Multi-Tenant RAG.
Delegates to core.deployment.RestoreManager to avoid duplicate logic.
"""

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.deployment.restore import RestoreManager, RestoreError


def main():
    parser = argparse.ArgumentParser(description="Enterprise RAG Automated Restore CLI")
    parser.add_argument("--archive", required=True, help="Path to backup archive (.tar.gz)")
    parser.add_argument("--db-host", default=None, help="PostgreSQL host override")
    parser.add_argument("--db-port", type=int, default=None, help="PostgreSQL port override")
    parser.add_argument("--db-user", default=None, help="PostgreSQL user override")
    parser.add_argument("--db-name", default=None, help="PostgreSQL database name override")
    parser.add_argument("--db-password", default=None, help="PostgreSQL password override")
    parser.add_argument("--skip-verify", action="store_true", help="Bypass cryptographic SHA-256 pre-restore verification")

    args = parser.parse_args()
    archive_path = Path(args.archive).resolve()

    mgr = RestoreManager(repo_root=REPO_ROOT)
    try:
        res = mgr.restore_from_archive(
            archive_path=archive_path,
            db_host=args.db_host,
            db_port=args.db_port,
            db_user=args.db_user,
            db_name=args.db_name,
            db_password=args.db_password,
            skip_verify=args.skip_verify,
        )
        print(json.dumps(res.to_dict(), indent=2))
        if res.success:
            print("\n[RESTORE SUCCESS] Database and artifact stores successfully restored.")
            sys.exit(0)
        else:
            print(f"\n[RESTORE FAILED] Errors encountered: {res.errors}", file=sys.stderr)
            sys.exit(1)
    except RestoreError as e:
        print(f"\n[RESTORE ERROR] {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
