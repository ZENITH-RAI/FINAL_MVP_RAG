"""
Batch Semantic Normalization Runner for Day 2.5 RAG System.

Processes raw chunks from 'chunks_store' using the semantic normalizer (phase4.normalize_chunks)
and saves the resulting normalized chunks into 'normalized_chunks_store'.

Outputs:
1. normalized_chunks_store/<doc_name>.json
   List of normalized chunk strings ready for Day 3 (Metadata Addition):
   ["# Title\\n\\n...", ...]
2. normalized_chunks_store/<doc_name>/chunk_001.md, chunk_002.md, ...
   Individual Markdown files for inspection and verification.

Usage:
    # Process all chunk files in chunks_store:
    python -m phase4.process_normalization

    # Process a single chunk JSON file:
    python -m phase4.process_normalization --file 1512.03385v1.json

    # Overwrite existing files:
    python -m phase4.process_normalization --overwrite
"""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import List, Optional

# Ensure local directory is on sys.path for direct script execution
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from offline.phase4_normalization.normalizer import normalize_chunks
    from offline.phase4_normalization.config import NormalizationConfig
except (ImportError, ValueError):
    try:
        from normalizer import normalize_chunks
        from config import NormalizationConfig
    except (ImportError, ValueError):
        from .normalizer import normalize_chunks
        from .config import NormalizationConfig

# Base workspace directory
BASE_DIR = Path(__file__).resolve().parent.parent
STORES_DIR = BASE_DIR / "stores"

if (STORES_DIR / "chunks_store").exists():
    DEFAULT_CHUNKS_STORE = STORES_DIR / "chunks_store"
    DEFAULT_NORMALIZED_CHUNKS_STORE = STORES_DIR / "normalized_chunks_store"
else:
    DEFAULT_CHUNKS_STORE = BASE_DIR / "chunks_store"
    DEFAULT_NORMALIZED_CHUNKS_STORE = BASE_DIR / "normalized_chunks_store"


def ensure_directories(directory: Path) -> None:
    """Ensures output directory exists."""
    directory.mkdir(parents=True, exist_ok=True)


def process_chunks_file(
    chunks_json_path: Path,
    output_dir: Path,
    config: Optional[NormalizationConfig] = None,
    overwrite: bool = False,
) -> Optional[List[str]]:
    """
    Normalizes a single chunk JSON file and saves the output.

    Returns:
        The normalized list of chunk strings, or None if skipped/failed.
    """
    doc_stem = chunks_json_path.stem
    output_path = output_dir / f"{doc_stem}.json"
    doc_chunk_dir = output_dir / doc_stem

    if output_path.exists() and not overwrite:
        print(f"[SKIPPED] '{doc_stem}' already exists in normalized_chunks_store (use --overwrite to re-process).")
        return None

    print(f"\n[NORMALIZING] {chunks_json_path.name}...")
    start_time = time.time()

    try:
        with open(chunks_json_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        if not isinstance(chunks, list):
            print(f"[ERROR] Invalid format in '{chunks_json_path.name}': expected JSON array.", file=sys.stderr)
            return None

        # Call the Day 2.5 primary public function
        normalized = normalize_chunks(chunks, config=config)

        # 1. Save consolidated normalized chunks JSON array
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(normalized, f, ensure_ascii=False, indent=2)

        # 2. Save individual Markdown files for human inspection
        doc_chunk_dir.mkdir(parents=True, exist_ok=True)
        for idx, chunk_str in enumerate(normalized, start=1):
            chunk_file = doc_chunk_dir / f"chunk_{idx:03d}.md"
            with open(chunk_file, "w", encoding="utf-8") as f:
                f.write(chunk_str)

        elapsed = time.time() - start_time

        print(f"[SUCCESS] {chunks_json_path.name} -> {len(normalized)} normalized chunks in {elapsed:.2f}s")
        print(f"          Saved Batch JSON: {output_path.relative_to(BASE_DIR)}")
        print(f"          Saved Chunk MDs:  {doc_chunk_dir.relative_to(BASE_DIR)}/*.md")

        return normalized

    except Exception as e:
        print(f"[ERROR] Failed to normalize '{chunks_json_path.name}': {e}", file=sys.stderr)
        return None


def run_batch(
    chunks_dir: Path,
    output_dir: Path,
    config: Optional[NormalizationConfig] = None,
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
    print(" DAY 2.5: SEMANTIC EXTRACTION & NORMALIZATION RUNNER")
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
            config=config,
            overwrite=overwrite,
        )
        if res is not None:
            processed_count += 1
            total_chunks += len(res)

    print("\n" + "=" * 60)
    print(f"Summary: Processed {processed_count}/{len(files)} files -> Normalized {total_chunks} chunks.")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Day 2.5 Semantic Extraction & Normalization Runner")
    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=DEFAULT_CHUNKS_STORE,
        help=f"Directory containing input chunk JSON files (default: {DEFAULT_CHUNKS_STORE})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_NORMALIZED_CHUNKS_STORE,
        help=f"Directory to save normalized chunks (default: {DEFAULT_NORMALIZED_CHUNKS_STORE})",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Process a specific chunk JSON file by name or path",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-3.5-flash-lite",
        help="Gemini model name (default: gemini-3.5-flash-lite)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files in normalized_chunks_store",
    )

    args = parser.parse_args()

    cfg = NormalizationConfig(
        model_name=args.model,
    )

    run_batch(
        chunks_dir=args.chunks_dir,
        output_dir=args.output_dir,
        config=cfg,
        overwrite=args.overwrite,
        single_file=args.file,
    )


if __name__ == "__main__":
    main()
