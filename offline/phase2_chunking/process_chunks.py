"""
Batch Chunker Runner for Day 2 RAG System.

Processes Markdown documents from 'md_store' using the semantic chunker
and saves the resulting chunks into 'chunks_store'.

Outputs:
1. chunks_store/<doc_name>.json
   Pure list[str] JSON array ready for Day 3 (Metadata Addition).
2. chunks_store/<doc_name>/chunk_001.md, chunk_002.md, ...
   Individual Markdown files for inspection and verification.

Usage:
    # Process all Markdown files in md_store:
    python process_chunks.py

    # Process with custom chunk parameters:
    python process_chunks.py --max-tokens 500 --min-tokens 50

    # Overwrite existing chunks:
    python process_chunks.py --overwrite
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
    from offline.phase2_chunking.chunker import chunk
    from offline.phase2_chunking.config import ChunkingConfig
    from offline.phase2_chunking.tokens import count_tokens
except (ImportError, ValueError):
    try:
        from chunker import chunk
        from config import ChunkingConfig
        from tokens import count_tokens
    except (ImportError, ValueError):
        from .chunker import chunk
        from .config import ChunkingConfig
        from .tokens import count_tokens

# Directory paths
BASE_DIR = Path(__file__).resolve().parent.parent
STORES_DIR = BASE_DIR / "stores"

if (STORES_DIR / "md_store").exists():
    DEFAULT_MD_STORE = STORES_DIR / "md_store"
    DEFAULT_CHUNKS_STORE = STORES_DIR / "chunks_store"
else:
    DEFAULT_MD_STORE = BASE_DIR / "phase1" / "md_store"
    DEFAULT_CHUNKS_STORE = BASE_DIR / "chunks_store"


def ensure_directories(chunks_dir: Path) -> None:
    """Ensures output chunks directory exists."""
    chunks_dir.mkdir(parents=True, exist_ok=True)


def process_markdown_file(
    md_path: Path,
    output_base_dir: Path,
    config: Optional[ChunkingConfig] = None,
    overwrite: bool = False,
) -> Optional[List[str]]:
    """
    Chunks a single Markdown document and saves the outputs into chunks_store.

    Returns:
        The list of chunk strings if processed, or None if skipped/failed.
    """
    doc_stem = md_path.stem
    json_path = output_base_dir / f"{doc_stem}.json"
    doc_chunk_dir = output_base_dir / doc_stem

    if json_path.exists() and not overwrite:
        print(f"[SKIPPED] '{doc_stem}' already exists in chunks_store (use --overwrite to re-process).")
        return None

    print(f"\n[CHUNKING] {md_path.name}...")
    start_time = time.time()

    try:
        with open(md_path, "r", encoding="utf-8") as f:
            markdown_text = f.read()

        chunks = chunk(markdown_text, config=config)

        if not chunks:
            print(f"[WARNING] No chunks generated for '{md_path.name}' (document empty or whitespace).")
            return []

        # 1. Save pure list[str] JSON array for Day 3 Metadata Addition
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)

        # 2. Save individual Markdown files for human inspection
        doc_chunk_dir.mkdir(parents=True, exist_ok=True)
        for idx, chunk_content in enumerate(chunks, start=1):
            chunk_file = doc_chunk_dir / f"chunk_{idx:03d}.md"
            with open(chunk_file, "w", encoding="utf-8") as f:
                f.write(chunk_content)

        elapsed = time.time() - start_time
        token_counts = [count_tokens(c) for c in chunks]

        min_tok = min(token_counts)
        max_tok = max(token_counts)
        avg_tok = sum(token_counts) / len(token_counts)

        print(f"[SUCCESS] {md_path.name} -> {len(chunks)} chunks in {elapsed:.2f}s")
        print(f"          Tokens: Min={min_tok}, Max={max_tok}, Avg={avg_tok:.1f}")
        print(f"          Saved JSON: {json_path.relative_to(BASE_DIR)}")
        print(f"          Saved MDs:  {doc_chunk_dir.relative_to(BASE_DIR)}/*.md")

        return chunks

    except Exception as e:
        print(f"[ERROR] Failed to chunk '{md_path.name}': {e}", file=sys.stderr)
        return None


def run_batch(
    md_store_dir: Path,
    chunks_store_dir: Path,
    config: Optional[ChunkingConfig] = None,
    overwrite: bool = False,
    single_file: Optional[str] = None,
) -> None:
    """Processes all Markdown files in md_store_dir into chunks_store_dir."""
    ensure_directories(chunks_store_dir)

    if single_file:
        target = Path(single_file)
        if not target.is_absolute():
            target = md_store_dir / target
        if not target.exists():
            print(f"[ERROR] File not found: {target}", file=sys.stderr)
            sys.exit(1)
        files = [target]
    else:
        files = sorted(list(md_store_dir.glob("*.md")))

    if not files:
        print(f"[INFO] No Markdown files found in '{md_store_dir}'.")
        return

    print("=" * 60)
    print(" DAY 2: SEMANTIC MARKDOWN CHUNKING RUNNER")
    print("=" * 60)
    print(f"Input Directory:  {md_store_dir}")
    print(f"Output Directory: {chunks_store_dir}")
    print(f"Found Documents:  {len(files)}")
    print("=" * 60)

    total_chunks = 0
    processed_count = 0

    for md_file in files:
        res = process_markdown_file(
            md_file,
            output_base_dir=chunks_store_dir,
            config=config,
            overwrite=overwrite,
        )
        if res is not None:
            processed_count += 1
            total_chunks += len(res)

    print("\n" + "=" * 60)
    print(f"Summary: Processed {processed_count}/{len(files)} files -> Generated {total_chunks} chunks.")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Day 2 Semantic Markdown Chunker Runner")
    parser.add_argument(
        "--md-dir",
        type=Path,
        default=DEFAULT_MD_STORE,
        help=f"Directory containing input Markdown files (default: {DEFAULT_MD_STORE})",
    )
    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=DEFAULT_CHUNKS_STORE,
        help=f"Directory to save output chunks (default: {DEFAULT_CHUNKS_STORE})",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Process a specific markdown file by name or path",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=600,
        help="Maximum target tokens per chunk (default: 600)",
    )
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=40,
        help="Minimum tokens per standalone chunk (default: 40)",
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=80,
        help="Tokens of overlap for split narrative blocks (default: 80)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing chunks in chunks_store",
    )

    args = parser.parse_args()

    cfg = ChunkingConfig(
        max_chunk_tokens=args.max_tokens,
        min_chunk_tokens=args.min_tokens,
        overlap_tokens=args.overlap_tokens,
        include_heading_context=True,
    )

    run_batch(
        md_store_dir=args.md_dir,
        chunks_store_dir=args.chunks_dir,
        config=cfg,
        overwrite=args.overwrite,
        single_file=args.file,
    )


if __name__ == "__main__":
    main()
