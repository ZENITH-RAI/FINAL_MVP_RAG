@echo off & chcp 65001 >nul & python -x "%~f0" %* & pause & exit /b %ERRORLEVEL%
"""
delte.bat - Standalone Enterprise RAG Pipeline Data Purge & Reset Utility

Deletes all raw and processed data from pdf_store through PostgreSQL database:
  - offline/stores/pdf_store
  - offline/stores/md_store
  - offline/stores/chunks_store
  - offline/stores/normalized_chunks_store
  - offline/stores/enriched_chunks_store
  - offline/stores/embed_store
  - PostgreSQL database 'Ragstore' (document_chunks, documents)

Usage:
  delte.bat             (Interactive confirmation)
  delte.bat -y          (Non-interactive / force mode)
  delte.bat --dry-run   (Preview items without deleting)
  delte.bat --keep-pdf  (Keep raw input PDFs, clear downstream pipeline)
"""

import argparse
import os
from pathlib import Path
import shutil
import sys
from typing import Dict, List, Tuple

try:
    import dotenv
except ImportError:
    dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parent
OFFLINE_DIR = PROJECT_ROOT / "offline"
STORES_DIR = OFFLINE_DIR / "stores"

# Load environment
if dotenv:
    if (OFFLINE_DIR / ".env").exists():
        dotenv.load_dotenv(OFFLINE_DIR / ".env")
    if (PROJECT_ROOT / ".env").exists():
        dotenv.load_dotenv(PROJECT_ROOT / ".env")

TARGET_STORES = [
    "pdf_store",
    "md_store",
    "chunks_store",
    "normalized_chunks_store",
    "enriched_chunks_store",
    "embed_store",
]


def get_db_credentials() -> Dict[str, any]:
    return {
        "host": os.environ.get("POSTGRES_HOST", "localhost"),
        "port": int(os.environ.get("POSTGRES_PORT", 5432)),
        "user": os.environ.get("POSTGRES_USER", "postgres"),
        "password": os.environ.get("POSTGRES_PASSWORD", "zenith123"),
        "dbname": os.environ.get("POSTGRES_DB", "Ragstore"),
    }


def inspect_stores() -> Dict[str, List[Path]]:
    store_contents = {}
    for sub in TARGET_STORES:
        target = STORES_DIR / sub
        if target.exists():
            store_contents[sub] = list(target.iterdir())
        else:
            store_contents[sub] = []
    return store_contents


def clear_stores(dry_run: bool = False, keep_pdf: bool = False) -> Dict[str, int]:
    results = {}
    for sub in TARGET_STORES:
        if keep_pdf and sub == "pdf_store":
            results[sub] = 0
            continue

        target = STORES_DIR / sub
        deleted_count = 0

        if target.exists():
            for item in target.iterdir():
                deleted_count += 1
                if not dry_run:
                    try:
                        if item.is_file() or item.is_symlink():
                            item.unlink()
                        elif item.is_dir():
                            shutil.rmtree(item)
                    except Exception as e:
                        print(f"[WARN] Failed to delete {item}: {e}", file=sys.stderr)
        else:
            if not dry_run:
                target.mkdir(parents=True, exist_ok=True)

        if not dry_run:
            target.mkdir(parents=True, exist_ok=True)

        results[sub] = deleted_count
    return results


def clear_database(dry_run: bool = False) -> List[Tuple[str, int, str]]:
    results = []
    creds = get_db_credentials()

    try:
        import psycopg2
    except ImportError:
        return [("database", 0, "psycopg2 is not installed. Database could not be cleared.")]

    try:
        conn = psycopg2.connect(
            host=creds["host"],
            port=creds["port"],
            user=creds["user"],
            password=creds["password"],
            dbname=creds["dbname"],
            connect_timeout=5,
        )
    except Exception as e:
        return [("database", 0, f"Could not connect to PostgreSQL ({creds['dbname']} @ {creds['host']}:{creds['port']}): {e}")]

    try:
        tables_to_clear = ["document_chunks", "documents"]
        with conn.cursor() as cur:
            for tbl in tables_to_clear:
                cur.execute(
                    "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name = %s);",
                    (tbl,),
                )
                exists = cur.fetchone()[0]
                if not exists:
                    results.append((tbl, 0, "Table does not exist"))
                    continue

                cur.execute(f"SELECT COUNT(*) FROM {tbl};")
                count = cur.fetchone()[0]

                if not dry_run:
                    cur.execute(f"TRUNCATE TABLE {tbl} RESTART IDENTITY CASCADE;")
                    results.append((tbl, count, "Truncated successfully"))
                else:
                    results.append((tbl, count, "Dry-run (would be truncated)"))

            if not dry_run:
                conn.commit()
    except Exception as e:
        conn.rollback()
        results.append(("database_error", 0, str(e)))
    finally:
        conn.close()

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Delete all RAG data from PDF store through PostgreSQL database."
    )
    parser.add_argument(
        "-y", "--yes", "--force",
        dest="force",
        action="store_true",
        help="Bypass interactive confirmation prompt",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview files and database records to be deleted without deleting",
    )
    parser.add_argument(
        "--keep-pdf",
        action="store_true",
        help="Keep raw PDF documents in pdf_store, but purge chunks, embeddings, and database",
    )
    args = parser.parse_args()

    print("=" * 68)
    print("      ENTERPRISE RAG PIPELINE COMPLETE DATA PURGE & RESET")
    print("=" * 68)

    # 1. Inspect stores
    store_contents = inspect_stores()
    print("\n[DETECTED STORAGE ARTIFACTS]")
    for store_name, items in store_contents.items():
        if args.keep_pdf and store_name == "pdf_store":
            print(f"  - {store_name:24} : {len(items):3d} item(s) [PRESERVED (--keep-pdf)]")
        else:
            print(f"  - {store_name:24} : {len(items):3d} item(s)")

    # 2. Inspect DB counts
    creds = get_db_credentials()
    print(f"\n[TARGET DATABASE] {creds['dbname']} @ {creds['host']}:{creds['port']}")

    try:
        import psycopg2
        conn = psycopg2.connect(
            host=creds["host"],
            port=creds["port"],
            user=creds["user"],
            password=creds["password"],
            dbname=creds["dbname"],
            connect_timeout=3,
        )
        with conn.cursor() as cur:
            for tbl in ["document_chunks", "documents"]:
                cur.execute(
                    "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name = %s);",
                    (tbl,),
                )
                if cur.fetchone()[0]:
                    cur.execute(f"SELECT COUNT(*) FROM {tbl};")
                    cnt = cur.fetchone()[0]
                    print(f"  - Table '{tbl}': {cnt} record(s)")
        conn.close()
    except Exception as e:
        print(f"  [!] Note: PostgreSQL connection check: {e}")

    # 3. Confirmation prompt
    if not args.force and not args.dry_run:
        print("\n" + "!" * 68)
        print(" [WARNING] This action will permanently erase:")
        if not args.keep_pdf:
            print("   - All input PDFs in offline/stores/pdf_store")
        print("   - All generated Markdown in offline/stores/md_store")
        print("   - All raw chunks in offline/stores/chunks_store")
        print("   - All normalized chunks in offline/stores/normalized_chunks_store")
        print("   - All enriched chunks in offline/stores/enriched_chunks_store")
        print("   - All vector embeddings in offline/stores/embed_store")
        print(f"   - All records in PostgreSQL table 'document_chunks' ({creds['dbname']})")
        print("!" * 68)
        try:
            confirm = input("\nAre you sure you want to delete all data? (yes/no) [n]: ").strip().lower()
            if confirm not in ["y", "yes"]:
                print("\n[CANCELLED] Operation aborted by user. No data was deleted.\n")
                sys.exit(0)
        except (KeyboardInterrupt, EOFError):
            print("\n\n[CANCELLED] Operation aborted.\n")
            sys.exit(0)

    print("\n[EXECUTING PURGE]...")
    if args.dry_run:
        print("--- RUNNING IN DRY-RUN MODE (NO CHANGES COMMITTED) ---\n")

    # 4. Clear stores
    store_results = clear_stores(dry_run=args.dry_run, keep_pdf=args.keep_pdf)
    for sub, count in store_results.items():
        tag = "[DRY-RUN WOULD DELETE]" if args.dry_run else "[CLEARED]"
        print(f"  {tag} {sub:24}: {count} item(s)")

    # 5. Clear database
    db_results = clear_database(dry_run=args.dry_run)
    for tbl, count, msg in db_results:
        tag = "[DRY-RUN]" if args.dry_run else "[DB TRUNCATED]"
        print(f"  {tag} {tbl:24}: {count} record(s) -> {msg}")

    print("\n" + "=" * 68)
    if args.dry_run:
        print(" [COMPLETED] Dry run preview finished successfully.")
    else:
        print(" [COMPLETED] All data from PDF store through database has been wiped.")
        print(" Store folders have been reset and are ready for fresh documents.")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    main()
