#!/usr/bin/env python3
"""
Operational Rollback CLI for Enterprise Multi-Tenant RAG.

Usage:
  # Tier 1: Application rollback
  python scripts/rollback.py --tier application --image-tag rag-api:v2.0.1

  # Tier 2: Database migration rollback
  python scripts/rollback.py --tier database --steps 1

  # Tier 3: Corpus version rollback
  python scripts/rollback.py --tier corpus --tenant nepal_ai_corp --doc-id doc_123

  # Tier 4: Configuration rollback
  python scripts/rollback.py --tier configuration --env-backup .env.backup
"""

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.deployment.rollback import RollbackController, RollbackTier


def main():
    parser = argparse.ArgumentParser(description="Multi-Tier Deployment Rollback Controller")
    parser.add_argument(
        "--tier",
        required=True,
        choices=["application", "database", "corpus", "configuration", "all"],
        help="Rollback layer to execute",
    )
    # Tier 1 options
    parser.add_argument("--image-tag", default=None, help="Previous known-good Docker/k8s image tag")
    # Tier 2 options
    parser.add_argument("--steps", type=int, default=1, help="Number of migration down steps")
    parser.add_argument("--target-version", default=None, help="Target migration version to rollback to")
    # Tier 3 options
    parser.add_argument("--tenant", default="nepal_ai_corp", help="Tenant ID for corpus rollback")
    parser.add_argument("--doc-id", default=None, help="Document ID for corpus version rollback")
    parser.add_argument("--corpus-version", default=None, help="Target immutable version ID to restore")
    # Tier 4 options
    parser.add_argument("--env-backup", default=None, help="Path to backup environment file")

    args = parser.parse_args()
    ctrl = RollbackController()

    if args.tier == RollbackTier.APPLICATION.value:
        if not args.image_tag:
            print("[ERROR] --image-tag is required for application rollback", file=sys.stderr)
            sys.exit(1)
        res = ctrl.rollback_application(args.image_tag)
    elif args.tier == RollbackTier.DATABASE.value:
        res = ctrl.rollback_database_migration(steps=args.steps, target_version=args.target_version)
    elif args.tier == RollbackTier.CORPUS.value:
        if not args.doc_id:
            print("[ERROR] --doc-id is required for corpus rollback", file=sys.stderr)
            sys.exit(1)
        res = ctrl.rollback_corpus_version(tenant_id=args.tenant, doc_id=args.doc_id, target_version_id=args.corpus_version)
    elif args.tier == RollbackTier.CONFIGURATION.value:
        if not args.env_backup:
            print("[ERROR] --env-backup is required for configuration rollback", file=sys.stderr)
            sys.exit(1)
        res = ctrl.rollback_configuration(Path(args.env_backup))
    else:
        print(f"[ERROR] Unsupported tier: {args.tier}", file=sys.stderr)
        sys.exit(1)

    print(json.dumps(res.to_dict(), indent=2))
    if not res.success:
        print(f"\n[FAILURE] Rollback failed on tier '{res.tier}': {res.error}", file=sys.stderr)
        sys.exit(2)
    else:
        print(f"\n[SUCCESS] Rollback completed on tier '{res.tier}'.")
        sys.exit(0)


if __name__ == "__main__":
    main()
