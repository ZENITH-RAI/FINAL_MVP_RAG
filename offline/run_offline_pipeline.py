"""
Master End-to-End Offline RAG Pipeline Orchestrator.

Sequentially executes:
  Phase 1: Document Ingestion (Docling + PyMuPDF) -> stores/md_store
  Phase 2: Semantic Chunking (AST & Tables)       -> stores/chunks_store
  Phase 2.5: Semantic Normalization (Gemini Clean) -> stores/normalized_chunks_store (Optional: --skip-normalization)
  Phase 3: Metadata Enrichment (Tokens & Spans)   -> stores/enriched_chunks_store
  Phase 5: Vector Embedding (Gemini 768 MRL)      -> stores/embed_store
  Phase 6: Vector Storage (PostgreSQL + pgvector) -> document_chunks table

Usage:
  python offline/run_offline_pipeline.py
  python offline/run_offline_pipeline.py --file document_classifier-zenith.pdf
  python offline/run_offline_pipeline.py --skip-normalization
  python offline/run_offline_pipeline.py --skip-ingestion --skip-normalization
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

import dotenv

# -----------------------------------------------------------------------------
# DIRECTORY & ENVIRONMENT SETUP
# -----------------------------------------------------------------------------
OFFLINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = OFFLINE_DIR.parent
STORES_DIR = OFFLINE_DIR / "stores"

PDF_DIR = STORES_DIR / "pdf_store"
MD_DIR = STORES_DIR / "md_store"
CHUNKS_DIR = STORES_DIR / "chunks_store"
NORMALIZED_DIR = STORES_DIR / "normalized_chunks_store"
ENRICHED_DIR = STORES_DIR / "enriched_chunks_store"
EMBED_DIR = STORES_DIR / "embed_store"

# Load environment variables
if (OFFLINE_DIR / ".env").exists():
    dotenv.load_dotenv(OFFLINE_DIR / ".env")
if (PROJECT_ROOT / ".env").exists():
    dotenv.load_dotenv(PROJECT_ROOT / ".env")


def ensure_all_directories():
    """Ensures all store directories exist."""
    for d in [PDF_DIR, MD_DIR, CHUNKS_DIR, NORMALIZED_DIR, ENRICHED_DIR, EMBED_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def register_package(name: str, rel_path: str):
    """Loads a package directory and registers it in sys.modules for relative import resolution."""
    dir_path = (OFFLINE_DIR / rel_path).resolve()
    init_path = dir_path / "__init__.py"
    if not init_path.exists():
        raise FileNotFoundError(f"Missing __init__.py in: {dir_path}")

    parent_str = str(dir_path.parent)
    if parent_str not in sys.path:
        sys.path.insert(0, parent_str)

    spec = importlib.util.spec_from_file_location(
        name,
        str(init_path),
        submodule_search_locations=[str(dir_path)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# -----------------------------------------------------------------------------
# DYNAMIC MODULE LOADERS
# -----------------------------------------------------------------------------
def get_phase1_ingest():
    mod = register_package("ingestion", "phase1(ingestion)/ingestion")
    return mod.ingestion, mod.IngestionConfig


def get_phase2_chunk():
    mod = register_package("phase2", "phase2(chunking)")
    return mod.chunk, mod.ChunkingConfig


def get_phase4_normalizer():
    mod = register_package("phase4", "phase4(semantic+normalization)")
    return mod.normalize_chunks, mod.NormalizationConfig


def get_phase3_metadata():
    mod = register_package("phase3", "phase3(metadataadd)")
    return mod.add_metadata


def get_phase5_embedder():
    mod = register_package("phase5", "phase5(embedding)")
    return mod.embed_chunks, mod.EmbeddingConfig


def get_phase6_store():
    mod = register_package("phase6", "phase6(storage)")
    return mod.store.PgVectorStore, mod.database.init_db, mod.config.DatabaseConfig


# -----------------------------------------------------------------------------
# MAIN PIPELINE EXECUTION
# -----------------------------------------------------------------------------
def run_pipeline(
    target_file: Optional[str] = None,
    fast_ingest: bool = False,
    skip_ingestion: bool = False,
    skip_normalization: bool = False,
    skip_embedding: bool = False,
    skip_storage: bool = False,
    overwrite: bool = False,
    tenant_id: str = "nepal_ai_corp",
):
    print("=" * 76)
    print("       END-TO-END ENTERPRISE OFFLINE RAG PIPELINE (PHASES 1 - 6)       ")
    print("=" * 76)
    ensure_all_directories()

    # Determine candidate documents
    if target_file:
        pdf_candidates = [PDF_DIR / target_file] if (PDF_DIR / target_file).exists() else []
        if not pdf_candidates and not skip_ingestion:
            print(f"[ERROR] Specified file not found: {PDF_DIR / target_file}")
            sys.exit(1)
    else:
        pdf_candidates = [p for p in PDF_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"]

    print(f"[CONFIG] Tenant ID:           {tenant_id}")
    print(f"[CONFIG] PDF Candidates:      {len(pdf_candidates)} file(s)")
    print(f"[CONFIG] Fast Ingest (No OCR): {fast_ingest}")
    print(f"[CONFIG] Skip Ingestion:      {skip_ingestion}")
    print(f"[CONFIG] Skip Normalization:  {skip_normalization}")
    print(f"[CONFIG] Skip Embedding:      {skip_embedding}")
    print(f"[CONFIG] Skip Storage:        {skip_storage}")
    print("-" * 76)

    total_start = time.perf_counter()

    # =========================================================================
    # PHASE 1: INGESTION (Docling + PyMuPDF) -> stores/md_store
    # =========================================================================
    if not skip_ingestion and pdf_candidates:
        print("\n[PHASE 1] Document Ingestion & High-Fidelity Markdown Conversion...")
        ingest_fn, IngestCfg = get_phase1_ingest()
        cfg = IngestCfg(enable_ocr=not fast_ingest)

        for pdf_path in pdf_candidates:
            md_out = MD_DIR / f"{pdf_path.stem}.md"
            if md_out.exists() and not overwrite:
                print(f"  - [SKIP] {pdf_path.name} (Markdown already exists in md_store)")
                continue

            t0 = time.perf_counter()
            print(f"  - [INGESTING] {pdf_path.name}...")
            try:
                markdown_text = ingest_fn(str(pdf_path), config=cfg, image_output_dir=MD_DIR / "images")
                md_out.write_text(markdown_text, encoding="utf-8")
                elapsed = time.perf_counter() - t0
                print(f"    [DONE] Saved Markdown ({len(markdown_text)} chars) in {elapsed:.2f}s")
            except Exception as e:
                print(f"    [FAIL] Could not ingest {pdf_path.name}: {e}")
    else:
        print("\n[PHASE 1] Ingestion: SKIPPED or No new PDFs to process.")

    # Find all Markdown documents ready for chunking
    if target_file:
        stem = Path(target_file).stem
        md_files = [MD_DIR / f"{stem}.md"] if (MD_DIR / f"{stem}.md").exists() else []
    else:
        md_files = [m for m in MD_DIR.iterdir() if m.is_file() and m.suffix.lower() == ".md"]

    if not md_files:
        print("[NOTICE] No Markdown files found in stores/md_store to process.")
        return

    # =========================================================================
    # PHASE 2: SEMANTIC CHUNKING -> stores/chunks_store
    # =========================================================================
    print(f"\n[PHASE 2] Semantic & Recursive Markdown Chunking ({len(md_files)} document(s))...")
    chunk_fn, ChunkCfg = get_phase2_chunk()
    chunk_config = ChunkCfg()

    for md_path in md_files:
        doc_stem = md_path.stem
        chunk_json = CHUNKS_DIR / f"{doc_stem}.json"

        if chunk_json.exists() and not overwrite:
            print(f"  - [SKIP] {doc_stem} (Chunks already exist in chunks_store)")
            continue

        t0 = time.perf_counter()
        md_content = md_path.read_text(encoding="utf-8")
        chunks = chunk_fn(md_content, config=chunk_config)

        # Save JSON list[str]
        with open(chunk_json, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)

        # Also save individual chunk inspection files
        doc_sub = CHUNKS_DIR / doc_stem
        doc_sub.mkdir(parents=True, exist_ok=True)
        for i, c in enumerate(chunks, 1):
            (doc_sub / f"chunk_{i:03d}.md").write_text(c, encoding="utf-8")

        elapsed = time.perf_counter() - t0
        print(f"  - [DONE] {doc_stem}: Created {len(chunks)} chunk(s) in {elapsed:.2f}s")

    # =========================================================================
    # PHASE 2.5: SEMANTIC NORMALIZATION (Optional) -> stores/normalized_chunks_store
    # =========================================================================
    raw_chunk_files = [f for f in CHUNKS_DIR.iterdir() if f.is_file() and f.suffix == ".json"]

    if not skip_normalization:
        print(f"\n[PHASE 2.5] Semantic Normalization & LLM Artifact Cleaning ({len(raw_chunk_files)} file(s))...")
        norm_fn, NormCfg = get_phase4_normalizer()
        norm_config = NormCfg()

        for c_file in raw_chunk_files:
            doc_stem = c_file.stem
            norm_json = NORMALIZED_DIR / f"{doc_stem}.json"

            if norm_json.exists() and not overwrite:
                print(f"  - [SKIP] {doc_stem} (Normalized chunks already exist)")
                continue

            t0 = time.perf_counter()
            with open(c_file, "r", encoding="utf-8") as f:
                raw_chunks = json.load(f)

            print(f"  - [NORMALIZING] {doc_stem} ({len(raw_chunks)} chunks)...")
            normalized = norm_fn(raw_chunks, config=norm_config)

            with open(norm_json, "w", encoding="utf-8") as f:
                json.dump(normalized, f, indent=2, ensure_ascii=False)

            doc_sub = NORMALIZED_DIR / doc_stem
            doc_sub.mkdir(parents=True, exist_ok=True)
            for i, c in enumerate(normalized, 1):
                (doc_sub / f"chunk_{i:03d}.md").write_text(c, encoding="utf-8")

            elapsed = time.perf_counter() - t0
            print(f"    [DONE] Normalized {len(normalized)} chunk(s) in {elapsed:.2f}s")
    else:
        print("\n[PHASE 2.5] Semantic Normalization: SKIPPED via --skip-normalization flag.")

    # =========================================================================
    # PHASE 3: METADATA ENRICHMENT -> stores/enriched_chunks_store
    # =========================================================================
    print("\n[PHASE 3] Metadata Enrichment (Token Accounting, Page Spans, Tables)...")
    add_metadata_fn = get_phase3_metadata()

    for md_path in md_files:
        doc_stem = md_path.stem
        norm_json = NORMALIZED_DIR / f"{doc_stem}.json"
        raw_json = CHUNKS_DIR / f"{doc_stem}.json"

        if norm_json.exists() and not skip_normalization:
            input_json = norm_json
            source_type = "normalized"
        elif raw_json.exists():
            input_json = raw_json
            source_type = "raw"
        else:
            continue

        enriched_json = ENRICHED_DIR / f"{doc_stem}.json"
        if enriched_json.exists() and not overwrite:
            print(f"  - [SKIP] {doc_stem} (Enriched chunks already exist in enriched_chunks_store)")
            continue

        t0 = time.perf_counter()
        with open(input_json, "r", encoding="utf-8") as f:
            chunk_strings = json.load(f)

        doc_meta = {
            "doc_id": doc_stem,
            "source": f"{doc_stem}.pdf",
            "tenant_id": tenant_id,
        }

        enriched_records = add_metadata_fn(chunk_strings, doc_metadata=doc_meta)

        with open(enriched_json, "w", encoding="utf-8") as f:
            json.dump(enriched_records, f, indent=2, ensure_ascii=False)

        elapsed = time.perf_counter() - t0
        print(f"  - [DONE] {doc_stem}: Enriched {len(enriched_records)} chunk(s) from [{source_type}] in {elapsed:.2f}s")

    # =========================================================================
    # PHASE 5: VECTOR EMBEDDING -> stores/embed_store
    # =========================================================================
    enriched_files = [f for f in ENRICHED_DIR.iterdir() if f.is_file() and f.suffix == ".json"]

    if not skip_embedding and enriched_files:
        print(f"\n[PHASE 5] Dense Vector Embedding (Gemini 768 MRL) ({len(enriched_files)} file(s))...")
        embed_fn, EmbCfg = get_phase5_embedder()
        emb_config = EmbCfg()

        for e_file in enriched_files:
            doc_stem = e_file.stem
            embed_json = EMBED_DIR / f"{doc_stem}.json"

            if embed_json.exists() and not overwrite:
                print(f"  - [SKIP] {doc_stem} (Embeddings already exist in embed_store)")
                continue

            t0 = time.perf_counter()
            with open(e_file, "r", encoding="utf-8") as f:
                enriched_chunks = json.load(f)

            print(f"  - [EMBEDDING] {doc_stem} ({len(enriched_chunks)} chunks, model: {emb_config.model_name})...")
            embedded_chunks = embed_fn(enriched_chunks, config=emb_config)

            with open(embed_json, "w", encoding="utf-8") as f:
                json.dump(embedded_chunks, f, indent=2, ensure_ascii=False)

            elapsed = time.perf_counter() - t0
            print(f"    [DONE] Generated 768-dim embeddings for {len(embedded_chunks)} chunk(s) in {elapsed:.2f}s")
    else:
        print("\n[PHASE 5] Vector Embedding: SKIPPED or No files to process.")

    # =========================================================================
    # PHASE 6: POSTGRESQL + PGVECTOR STORAGE
    # =========================================================================
    embed_files = [f for f in EMBED_DIR.iterdir() if f.is_file() and f.suffix == ".json"]

    if not skip_storage and embed_files:
        print(f"\n[PHASE 6] Storage & PostgreSQL Indexing (HNSW Cosine + FTS GIN)...")
        try:
            PgVectorStore, init_db, DatabaseConfig = get_phase6_store()
            db_cfg = DatabaseConfig.from_env()

            # Attempt schema initialization
            try:
                schema_path = OFFLINE_DIR / "phase6(storage)" / "schema.sql"
                init_db(config=db_cfg, schema_file=schema_path)
                print(f"  - [DB INIT] PostgreSQL schema verified on database '{db_cfg.database}'")
            except Exception as e:
                print(f"  - [DB INIT NOTE] {e}")

            store = PgVectorStore(config=db_cfg)

            total_inserted = 0
            for ef in embed_files:
                doc_stem = ef.stem
                with open(ef, "r", encoding="utf-8") as f:
                    chunks_to_insert = json.load(f)

                t0 = time.perf_counter()
                count = store.ingest_chunks(
                    chunks=chunks_to_insert,
                    tenant_id=tenant_id,
                    doc_id=doc_stem,
                )
                total_inserted += count
                elapsed = time.perf_counter() - t0
                print(f"  - [UPSERTED] {doc_stem}: {count} chunk(s) stored in PostgreSQL ({elapsed:.2f}s)")

            print(f"\n[SUCCESS] Phase 6 complete: Total {total_inserted} chunk(s) stored under tenant '{tenant_id}'.")

        except Exception as e:
            print(f"\n[DATABASE WARNING] Could not complete Phase 6 storage: {e}")
            print("Ensure PostgreSQL is running with credentials defined in .env and pgvector extension installed.")
    else:
        print("\n[PHASE 6] Storage: SKIPPED or No embed files to insert.")

    total_time = time.perf_counter() - total_start
    print("\n" + "=" * 76)
    print(f" [ALL PHASES COMPLETED] Total Execution Time: {total_time:.2f}s")
    print("=" * 76)


# -----------------------------------------------------------------------------
# CLI ENTRY POINT
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Master Offline RAG Pipeline (Phases 1 to 6)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Target a specific document filename (e.g. document_classifier-zenith.pdf)",
    )
    parser.add_argument(
        "--fast-ingest",
        action="store_true",
        help="Fast ingestion mode (disables OCR for clean text PDFs, ~10x faster on CPU)",
    )
    parser.add_argument(
        "--skip-ingestion",
        action="store_true",
        help="Skip Phase 1 (use existing markdown in stores/md_store)",
    )
    parser.add_argument(
        "--skip-normalization",
        action="store_true",
        help="Skip Phase 2.5 (LLM rewriting) to conserve API quota and latency",
    )
    parser.add_argument(
        "--skip-embedding",
        action="store_true",
        help="Skip Phase 5 (Vector Embedding)",
    )
    parser.add_argument(
        "--skip-storage",
        action="store_true",
        help="Skip Phase 6 (PostgreSQL Vector Storage)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Force overwrite of all intermediate artifacts",
    )
    parser.add_argument(
        "--tenant-id",
        type=str,
        default="nepal_ai_corp",
        help="Tenant ID for multi-tenant isolation scope",
    )

    args = parser.parse_args()

    run_pipeline(
        target_file=args.file,
        fast_ingest=args.fast_ingest,
        skip_ingestion=args.skip_ingestion,
        skip_normalization=args.skip_normalization,
        skip_embedding=args.skip_embedding,
        skip_storage=args.skip_storage,
        overwrite=args.overwrite,
        tenant_id=args.tenant_id,
    )
