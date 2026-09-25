"""
Batch Embedding Runner for Day 4 RAG System.

Processes enriched chunks from 'stores/enriched_chunks_store' using Gemini embedding
and saves the resulting embedded chunks into 'stores/embed_store'.

Outputs:
stores/embed_store/<doc_name>.json
    [
        {
            "text": "...",
            "metadata": { ... },
            "embedding": [0.0123, -0.0456, ...]
        },
        ...
    ]

Usage:
    # Process all files:
    python "offline/phase5_embedding/process_embedding.py"

    # Process a single file:
    python "offline/phase5_embedding/process_embedding.py" --file attention_is_all_you_need.json

    # Overwrite existing files:
    python "offline/phase5_embedding/process_embedding.py" --overwrite
"""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

# Ensure package directory is in sys.path for direct script execution
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from offline.phase5_embedding.embedder import EmbeddingConfig, embed_chunks
except ImportError:
    try:
        from embedder import EmbeddingConfig, embed_chunks
    except ImportError:
        from .embedder import EmbeddingConfig, embed_chunks

# Base directory discovery
BASE_DIR = SCRIPT_DIR.parent
STORES_DIR = BASE_DIR / "stores"

if (STORES_DIR / "enriched_chunks_store").exists():
    DEFAULT_INPUT_DIR = STORES_DIR / "enriched_chunks_store"
    DEFAULT_OUTPUT_DIR = STORES_DIR / "embed_store"
elif (BASE_DIR / "enriched_chunks_store").exists():
    DEFAULT_INPUT_DIR = BASE_DIR / "enriched_chunks_store"
    DEFAULT_OUTPUT_DIR = BASE_DIR / "embed_store"
else:
    DEFAULT_INPUT_DIR = STORES_DIR / "enriched_chunks_store"
    DEFAULT_OUTPUT_DIR = STORES_DIR / "embed_store"


def process_enriched_file(
    file_path: Path,
    output_dir: Path,
    config: Optional[EmbeddingConfig] = None,
    overwrite: bool = False,
) -> Optional[List[Dict[str, Any]]]:
    """
    Processes a single enriched chunks JSON file and saves the output to output_dir.
    """
    doc_stem = file_path.stem
    output_path = output_dir / f"{doc_stem}.json"

    if output_path.exists() and not overwrite:
        print(f"[SKIPPED] '{output_path.name}' already exists in embed_store (use --overwrite to re-process).")
        return None

    print(f"\n[EMBEDDING] {file_path.name}...")
    start_time = time.time()

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        if not isinstance(chunks, list):
            print(f"[ERROR] Invalid format in '{file_path.name}': expected JSON list.", file=sys.stderr)
            return None

        # Call primary Day 4 function
        embedded_chunks = embed_chunks(chunks, config=config)

        # Save to output file
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(embedded_chunks, f, ensure_ascii=False, indent=2)

        elapsed = time.time() - start_time
        sample_dim = len(embedded_chunks[0]["embedding"]) if embedded_chunks else 0

        print(f"[SUCCESS] {file_path.name} -> {len(embedded_chunks)} chunks embedded in {elapsed:.2f}s")
        print(f"          Vector Dimension: {sample_dim}")
        print(f"          Saved to:         {output_path}")

        return embedded_chunks

    except Exception as e:
        print(f"[ERROR] Failed to embed '{file_path.name}': {e}", file=sys.stderr)
        return None


def run_batch(
    input_dir: Path,
    output_dir: Path,
    config: Optional[EmbeddingConfig] = None,
    overwrite: bool = False,
    single_file: Optional[str] = None,
) -> None:
    """Processes all JSON files in input_dir and writes embedded chunks to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if single_file:
        target = Path(single_file)
        if not target.is_absolute():
            target = input_dir / target
        if not target.exists():
            print(f"[ERROR] File not found: {target}", file=sys.stderr)
            sys.exit(1)
        files = [target]
    else:
        files = sorted(list(input_dir.glob("*.json")))

    if not files:
        print(f"[INFO] No JSON files found in '{input_dir}'.")
        return

    print("=" * 65)
    print(" DAY 4: GEMINI EMBEDDING RUNNER")
    print("=" * 65)
    print(f"Input Directory:  {input_dir}")
    print(f"Output Directory: {output_dir}")
    print(f"Model:            {config.model_name if config else 'gemini-embedding-001'}")
    print(f"Dimensionality:   {config.output_dimensionality if config else 768}")
    print(f"Batch Size:       {config.batch_size if config else 20}")
    print(f"Files to Process: {len(files)}")
    print("=" * 65)

    total_chunks = 0
    processed_files = 0

    for f in files:
        res = process_enriched_file(
            f,
            output_dir=output_dir,
            config=config,
            overwrite=overwrite,
        )
        if res is not None:
            processed_files += 1
            total_chunks += len(res)

    print("\n" + "=" * 65)
    print(f"Embedding Summary: Embedded {total_chunks} chunks across {processed_files}/{len(files)} files.")
    print(f"Vectors stored at: {output_dir}")
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(description="Day 4 Gemini Embedding Runner")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing enriched chunks JSON files (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save embedded chunk JSON files (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Process a specific JSON file name or path",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-embedding-001",
        help="Gemini embedding model (default: gemini-embedding-001)",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=768,
        help="Vector dimensionality (e.g. 768, 1536, 3072, or 0 for native). Default: 768",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Number of chunks per API request (default: 20)",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Apply L2 normalization to output vectors",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files in embed_store",
    )

    args = parser.parse_args()

    dim = args.dim if args.dim > 0 else None
    cfg = EmbeddingConfig(
        model_name=args.model,
        output_dimensionality=dim,
        batch_size=args.batch_size,
        normalize=args.normalize,
    )

    run_batch(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        config=cfg,
        overwrite=args.overwrite,
        single_file=args.file,
    )


if __name__ == "__main__":
    main()
