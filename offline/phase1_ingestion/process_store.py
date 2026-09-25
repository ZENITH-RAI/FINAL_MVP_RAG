"""
Batch and Watcher Ingestion Runner for Day 1 RAG System.

Monitors 'pdf_store' for input documents (PDFs, PPTX, etc.),
ingests them using the Day 1 ingestion module, and writes the
resulting structure-preserving Markdown to 'md_store'.

Usage:
    # 1. Process all pending PDFs currently in pdf_store:
    python process_store.py

    # 2. Continuously watch pdf_store for any newly dropped PDFs:
    python process_store.py --watch
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Set

try:
    from offline.phase1_ingestion.ingestion import IngestionConfig, IngestionError, ingestion
except ImportError:
    try:
        from .ingestion import IngestionConfig, IngestionError, ingestion
    except (ImportError, ValueError):
        from ingestion import IngestionConfig, IngestionError, ingestion

# Directory definitions
BASE_DIR = Path(__file__).resolve().parent
PARENT_STORES = BASE_DIR.parent / "stores"

PDF_STORE_DIR = PARENT_STORES / "pdf_store" if (PARENT_STORES / "pdf_store").exists() else BASE_DIR / "pdf_store"
MD_STORE_DIR = PARENT_STORES / "md_store" if (PARENT_STORES / "md_store").exists() else BASE_DIR / "md_store"


def ensure_directories() -> None:
    """Ensures input and output directories exist."""
    PDF_STORE_DIR.mkdir(parents=True, exist_ok=True)
    MD_STORE_DIR.mkdir(parents=True, exist_ok=True)
    (MD_STORE_DIR / "images").mkdir(parents=True, exist_ok=True)


def process_file(
    file_path: Path,
    output_dir: Path = MD_STORE_DIR,
    config: IngestionConfig = None,
    overwrite: bool = False,
) -> bool:
    """
    Ingests a single document and writes the output Markdown file.

    Returns:
        True if the file was processed and saved, False if skipped or failed.
    """
    out_file = output_dir / f"{file_path.stem}.md"

    if out_file.exists() and not overwrite:
        return False

    print(f"\n[INGESTING] {file_path.name}...")

    try:
        markdown_content = ingestion(
            file_path,
            config=config,
            image_output_dir=output_dir,
        )
        out_file.write_text(markdown_content, encoding="utf-8")
        print(f"[SUCCESS] Saved Markdown to: {out_file.relative_to(BASE_DIR)}")
        return True
    except IngestionError as e:
        print(f"[ERROR] Failed to ingest '{file_path.name}': {e}", file=sys.stderr)
        return False
    except Exception as e:
        print(f"[UNEXPECTED ERROR] {file_path.name}: {e}", file=sys.stderr)
        return False


def process_all_files(
    input_dir: Path = PDF_STORE_DIR,
    output_dir: Path = MD_STORE_DIR,
    config: IngestionConfig = None,
    overwrite: bool = False,
) -> int:
    """
    Scans the input directory and processes all supported documents.

    Returns:
        Number of documents successfully processed.
    """
    cfg = config or IngestionConfig()
    ensure_directories()

    # Find all files with supported extensions
    candidate_files = [
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in cfg.supported_extensions
    ]

    if not candidate_files:
        print(f"[INFO] No document files found in: {input_dir.relative_to(BASE_DIR)}/")
        return 0

    print(f"[INFO] Found {len(candidate_files)} document(s) in {input_dir.relative_to(BASE_DIR)}/")

    processed_count = 0
    for file_path in candidate_files:
        if process_file(file_path, output_dir=output_dir, config=cfg, overwrite=overwrite):
            processed_count += 1

    return processed_count


def watch_directory(
    input_dir: Path = PDF_STORE_DIR,
    output_dir: Path = MD_STORE_DIR,
    poll_interval_seconds: float = 2.0,
    config: IngestionConfig = None,
) -> None:
    """
    Continuously polls input_dir and processes any new or updated documents.
    """
    cfg = config or IngestionConfig()
    ensure_directories()

    print(f"[WATCHER ACTIVE] Monitoring '{input_dir.relative_to(BASE_DIR)}/' for new documents...")
    print(f"[WATCHER ACTIVE] Converted Markdown files will be saved to '{output_dir.relative_to(BASE_DIR)}/'")
    print("Press Ctrl+C to stop.\n")

    processed_mtimes: dict[str, float] = {}

    try:
        while True:
            candidate_files = [
                p for p in input_dir.iterdir()
                if p.is_file() and p.suffix.lower() in cfg.supported_extensions
            ]

            for file_path in candidate_files:
                try:
                    mtime = file_path.stat().st_mtime
                    out_file = output_dir / f"{file_path.stem}.md"

                    # Process if new, modified, or output markdown doesn't exist yet
                    if (
                        file_path.name not in processed_mtimes
                        or processed_mtimes[file_path.name] != mtime
                        or not out_file.exists()
                    ):
                        success = process_file(
                            file_path,
                            output_dir=output_dir,
                            config=cfg,
                            overwrite=True,
                        )
                        if success:
                            processed_mtimes[file_path.name] = mtime

                except FileNotFoundError:
                    # File may have been removed or moved during iteration
                    continue

            time.sleep(poll_interval_seconds)

    except KeyboardInterrupt:
        print("\n[WATCHER STOPPED] Exiting monitoring mode.")


def main():
    parser = argparse.ArgumentParser(
        description="Ingest documents from 'pdf_store' and save Markdown into 'md_store'."
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Run continuously in watch mode, automatically processing new PDFs as they are added.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-process and overwrite existing Markdown files in md_store.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=2.0,
        help="Polling interval in seconds when running with --watch (default: 2.0s).",
    )

    args = parser.parse_args()

    ensure_directories()

    if args.watch:
        watch_directory(poll_interval_seconds=args.poll_interval)
    else:
        count = process_all_files(overwrite=args.force)
        print(f"\n[COMPLETED] Successfully processed {count} document(s).")


if __name__ == "__main__":
    main()
