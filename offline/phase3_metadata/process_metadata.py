"""
Batch Metadata Enricher Runner for Day 3 RAG System.

Processes raw chunks from 'chunks_store' using the standalone metadata module (phase3.add_metadata)
and saves the resulting enriched chunks into 'metadata_store'.

Outputs:
1. metadata_store/<doc_name>.json
   List of enriched chunk dictionaries ready for Day 4 (Embedding & Storage):
   [
       {
           "text": "...",
           "metadata": { ... }
       },
       ...
   ]

Usage:
    # Process all chunk files in chunks_store:
    python -m phase3.process_metadata

    # Process a single chunk JSON file:
    python -m phase3.process_metadata --file 1512.03385v1.json

    # Specify custom input and output directories:
    python -m phase3.process_metadata --chunks-dir chunks_store --output-dir metadata_store
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

# Ensure local directory is on sys.path for direct script execution
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from offline.phase3_metadata.metadata import add_metadata
except (ImportError, ValueError):
    try:
        from metadata import add_metadata
    except (ImportError, ValueError):
        from .metadata import add_metadata

# Base workspace directory
BASE_DIR = Path(__file__).resolve().parent.parent
STORES_DIR = BASE_DIR / "stores"
if STORES_DIR.exists():
    DEFAULT_CHUNKS_STORE = STORES_DIR / "normalized_chunks_store" if (STORES_DIR / "normalized_chunks_store").exists() else STORES_DIR / "chunks_store"
    DEFAULT_ENRICHED_CHUNKS_STORE = STORES_DIR / "enriched_chunks_store"
else:
    DEFAULT_CHUNKS_STORE = BASE_DIR / "chunks_store"
    DEFAULT_ENRICHED_CHUNKS_STORE = BASE_DIR / "enriched_chunks_store"


def ensure_directories(directory: Path) -> None:
    """Ensures output directory exists."""
    directory.mkdir(parents=True, exist_ok=True)


def process_chunks_file(
    chunks_json_path: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> Optional[List[Dict[str, Any]]]:
    """
    Enriches a single chunk JSON file with metadata and saves the output.

    Returns:
        The enriched list of chunk objects, or None if skipped/failed.
    """
    doc_stem = chunks_json_path.stem
    output_path = output_dir / f"{doc_stem}.json"
    doc_chunk_dir = output_dir / doc_stem

    if output_path.exists() and not overwrite:
        print(f"[SKIPPED] '{doc_stem}' already exists in enriched_chunks_store (use --overwrite to re-process).")
        return None

    print(f"\n[ENRICHING] {chunks_json_path.name}...")
    start_time = time.time()

    try:
        with open(chunks_json_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        if not isinstance(chunks, list):
            print(f"[ERROR] Invalid format in '{chunks_json_path.name}': expected JSON array.", file=sys.stderr)
            return None

        # Call the Day 3 primary public function
        doc_metadata = {"doc_id": doc_stem}
        enriched = add_metadata(chunks, doc_metadata=doc_metadata)

        # 1. Save consolidated enriched chunks JSON array for Day 4 Embedding
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(enriched, f, ensure_ascii=False, indent=2)

        # 2. Save individual JSON files for human inspection
        doc_chunk_dir.mkdir(parents=True, exist_ok=True)
        for idx, item in enumerate(enriched, start=1):
            chunk_file = doc_chunk_dir / f"chunk_{idx:03d}.json"
            with open(chunk_file, "w", encoding="utf-8") as f:
                json.dump(item, f, ensure_ascii=False, indent=2)

        elapsed = time.time() - start_time

        # Compile statistics
        content_types = Counter(item["metadata"]["content_type"] for item in enriched)
        tables_count = sum(1 for item in enriched if item["metadata"].get("has_table"))
        lists_count = sum(1 for item in enriched if item["metadata"].get("has_list"))
        sections = set(item["metadata"]["section"] for item in enriched if item["metadata"].get("section"))

        try:
            rel_output = output_path.resolve().relative_to(BASE_DIR)
            rel_chunk_dir = doc_chunk_dir.resolve().relative_to(BASE_DIR)
        except Exception:
            rel_output = output_path
            rel_chunk_dir = doc_chunk_dir

        print(f"[SUCCESS] {chunks_json_path.name} -> {len(enriched)} enriched chunks in {elapsed:.3f}s")
        print(f"          Content Types: {dict(content_types)}")
        print(f"          Tables: {tables_count} chunks | Lists: {lists_count} chunks | Sections: {len(sections)}")
        print(f"          Saved Batch JSON: {rel_output}")
        print(f"          Saved Chunk JSONs: {rel_chunk_dir}/*.json")

        return enriched

    except Exception as e:
        print(f"[ERROR] Failed to enrich '{chunks_json_path.name}': {e}", file=sys.stderr)
        return None


def run_batch(
    chunks_dir: Path,
    output_dir: Path,
    overwrite: bool = False,
    single_file: Optional[str] = None,
) -> None:
    """Processes chunk JSON files in chunks_dir and writes outputs to output_dir."""
    ensure_directories(output_dir)

    if single_file:
        target = Path(single_file)
        if not target.is_absolute():
            target = chunks_dir / target
        if not target.exists():
            print(f"[ERROR] File not found: {target}", file=sys.stderr)
            sys.exit(1)
        files = [target]
    else:
        files = sorted(list(chunks_dir.glob("*.json")))

    if not files:
        print(f"[INFO] No chunk JSON files found in '{chunks_dir}'.")
        return

    print("=" * 60)
    print(" DAY 3: METADATA ENRICHMENT MODULE RUNNER")
    print("=" * 60)
    print(f"Input Directory:  {chunks_dir}")
    print(f"Output Directory: {output_dir}")
    print(f"Found Documents:  {len(files)}")
    print("=" * 60)

    total_chunks = 0
    processed_count = 0

    for chunk_file in files:
        res = process_chunks_file(
            chunk_file,
            output_dir=output_dir,
            overwrite=overwrite,
        )
        if res is not None:
            processed_count += 1
            total_chunks += len(res)

    print("\n" + "=" * 60)
    print(f"Summary: Processed {processed_count}/{len(files)} files -> Enriched {total_chunks} chunks.")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Day 3 Metadata Enrichment Module Runner")
    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=DEFAULT_CHUNKS_STORE,
        help=f"Directory containing input chunk JSON files (default: {DEFAULT_CHUNKS_STORE})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ENRICHED_CHUNKS_STORE,
        help=f"Directory to save metadata-enriched chunks (default: {DEFAULT_ENRICHED_CHUNKS_STORE})",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Process a specific chunk JSON file by name or path",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files in enriched_chunks_store",
    )

    args = parser.parse_args()

    run_batch(
        chunks_dir=args.chunks_dir,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
        single_file=args.file,
    )


if __name__ == "__main__":
    main()
