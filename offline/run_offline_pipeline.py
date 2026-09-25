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
GRAPH_DIR = STORES_DIR / "graph_store"

# Central storage manager
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from core.storage import get_storage_manager
    _storage_mgr = get_storage_manager()
except Exception:
    _storage_mgr = None

try:
    from core.provenance import compute_content_hash, generate_run_id, generate_version_id
except Exception:
    import hashlib, uuid
    def compute_content_hash(t):
        b = t.encode("utf-8") if isinstance(t, str) else bytes(t)
        return hashlib.sha256(b).hexdigest()
    def generate_run_id():
        return f"run_{uuid.uuid4().hex[:12]}"
    def generate_version_id(h, r=None):
        return f"v_{h[:16]}"


def get_tenant_stores(tenant_id: str) -> Dict[str, Path]:
    """Returns the tenant-partitioned storage directories."""
    if _storage_mgr:
        return {
            "pdf": _storage_mgr.get_store_dir(tenant_id, "pdf_store"),
            "md": _storage_mgr.get_store_dir(tenant_id, "md_store"),
            "chunks": _storage_mgr.get_store_dir(tenant_id, "chunks_store"),
            "norm": _storage_mgr.get_store_dir(tenant_id, "normalized_chunks_store"),
            "enriched": _storage_mgr.get_store_dir(tenant_id, "enriched_chunks_store"),
            "embed": _storage_mgr.get_store_dir(tenant_id, "embed_store"),
            "graph": _storage_mgr.get_store_dir(tenant_id, "graph_store"),
        }
    else:
        root = STORES_DIR / tenant_id
        dirs = {
            "pdf": root / "pdf_store",
            "md": root / "md_store",
            "chunks": root / "chunks_store",
            "norm": root / "normalized_chunks_store",
            "enriched": root / "enriched_chunks_store",
            "embed": root / "embed_store",
            "graph": root / "graph_store",
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        return dirs


def ensure_all_directories(tenant_id: str = "nepal_ai_corp"):
    """Ensures all store directories exist for the specified tenant."""
    stores = get_tenant_stores(tenant_id)
    for d in stores.values():
        d.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# PHASE MODULE LOADERS
# -----------------------------------------------------------------------------
def get_phase1_ingest():
    from offline.phase1_ingestion.ingestion import ingestion, IngestionConfig
    return ingestion, IngestionConfig


def get_phase2_chunk():
    from offline.phase2_chunking import chunk, ChunkingConfig
    return chunk, ChunkingConfig


def get_phase4_normalizer():
    from offline.phase4_normalization import normalize_chunks, NormalizationConfig
    return normalize_chunks, NormalizationConfig


def get_phase3_metadata():
    from offline.phase3_metadata import add_metadata
    return add_metadata


def get_phase5_embedder():
    from offline.phase5_embedding import embed_chunks, EmbeddingConfig
    return embed_chunks, EmbeddingConfig


def get_phase6_store():
    from offline.phase6_storage.store import PgVectorStore
    from offline.phase6_storage.database import init_db
    from offline.phase6_storage.config import DatabaseConfig
    return PgVectorStore, init_db, DatabaseConfig


def get_phase_kg():
    from offline.phase_kg import extract_graph_from_chunks, KGExtractionConfig, GraphStore, init_graph_db
    return extract_graph_from_chunks, KGExtractionConfig, GraphStore, init_graph_db


# -----------------------------------------------------------------------------
# MAIN PIPELINE EXECUTION
# -----------------------------------------------------------------------------
def run_pipeline(
    target_file: Optional[str] = None,
    fast_ingest: bool = False,
    skip_ingestion: bool = False,
    skip_normalization: bool = False,
    skip_graph: bool = False,
    skip_embedding: bool = False,
    skip_storage: bool = False,
    overwrite: bool = False,
    tenant_id: str = "nepal_ai_corp",
    measured: bool = False,
):
    print("=" * 76)
    print("     END-TO-END ENTERPRISE OFFLINE RAG + GRAPHRAG PIPELINE (PHASES 1-6.5)  ")
    print("=" * 76)
    ensure_all_directories(tenant_id)
    t_stores = get_tenant_stores(tenant_id)
    PDF_DIR = t_stores["pdf"]
    MD_DIR = t_stores["md"]
    CHUNKS_DIR = t_stores["chunks"]
    NORMALIZED_DIR = t_stores["norm"]
    ENRICHED_DIR = t_stores["enriched"]
    EMBED_DIR = t_stores["embed"]
    GRAPH_DIR = t_stores["graph"]

    import shutil

    # Determine candidate documents
    if target_file:
        target_path = Path(target_file)
        pdf_candidates = []
        candidates_to_check = [
            PDF_DIR / target_file,
            PDF_DIR / target_path.name,
            target_path if target_path.is_file() else None,
            PROJECT_ROOT / target_file,
            PROJECT_ROOT / "scratch" / target_path.name,
            STORES_DIR / "pdf_store" / tenant_id / target_path.name,
            STORES_DIR / "pdf_store" / target_path.name,
            STORES_DIR / tenant_id / "pdf_store" / target_path.name,
        ]
        for cand in candidates_to_check:
            if cand and cand.exists() and cand.is_file():
                dest = PDF_DIR / cand.name
                if cand.resolve() != dest.resolve():
                    shutil.copy2(cand, dest)
                pdf_candidates = [dest]
                break
        if not pdf_candidates and not skip_ingestion:
            print(f"[ERROR] Specified file not found in tenant store or legacy store: {target_file}")
            sys.exit(1)
    else:
        pdf_candidates = [p for p in PDF_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"]
        alt_dirs = [STORES_DIR / "pdf_store" / tenant_id, STORES_DIR / "pdf_store"]
        for ad in alt_dirs:
            if ad.exists() and ad.is_dir():
                for p in ad.iterdir():
                    if p.is_file() and p.suffix.lower() == ".pdf":
                        dest = PDF_DIR / p.name
                        if not dest.exists():
                            shutil.copy2(p, dest)
        pdf_candidates = [p for p in PDF_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"]

    print(f"[CONFIG] Tenant ID:           {tenant_id}")
    print(f"[CONFIG] PDF Candidates:      {len(pdf_candidates)} file(s)")
    print(f"[CONFIG] Fast Ingest (No OCR): {fast_ingest}")
    print(f"[CONFIG] Skip Ingestion:      {skip_ingestion}")
    print(f"[CONFIG] Skip Normalization:  {skip_normalization}")
    print(f"[CONFIG] Skip GraphRAG:       {skip_graph}")
    print(f"[CONFIG] Skip Embedding:      {skip_embedding}")
    print(f"[CONFIG] Skip Storage:        {skip_storage}")
    print(f"[CONFIG] Measured Telemetry:  {measured}")
    print("-" * 76)

    if measured:
        from offline.orchestrator import IngestionOrchestrator
        orchestrator = IngestionOrchestrator(tenant_id=tenant_id)
        if not pdf_candidates:
            print("[NOTICE] No PDF candidates found for measured ingestion.")
            return
        for pdf_path in pdf_candidates:
            print(f"\n[MEASURED RUN] Ingesting {pdf_path.name} via IngestionOrchestrator...")
            record = orchestrator.ingest_document(
                pdf_path=pdf_path,
                fast_ingest=fast_ingest,
                skip_normalization=skip_normalization,
                skip_graph=skip_graph,
                skip_storage=skip_storage,
                overwrite=overwrite,
            )
            print(f"[MEASURED RESULT] Run ID: {record.ingestion_run_id} | Status: {record.status}")
            print(f"  - Markdown Report: {record.artifact_locations.get('report_markdown')}")
            print(f"  - JSON Report:     {record.artifact_locations.get('report_json')}")
            print(f"  - HTML Report:     {record.artifact_locations.get('report_html')}")
        return

    total_start = time.perf_counter()

    # =========================================================================
    # PHASE 1: INGESTION (Docling + PyMuPDF) -> stores/md_store
    # =========================================================================
    if not skip_ingestion and pdf_candidates:
        print("\n[PHASE 1] Document Ingestion & High-Fidelity Markdown Conversion...")
        ingest_fn, IngestCfg = get_phase1_ingest()
        cfg = IngestCfg(
            enable_ocr=not fast_ingest,
            enable_table_structure=not fast_ingest,
            enable_diagram_enrichment=not fast_ingest,
            enable_formula_vision=not fast_ingest,
        )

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

        # Also save individual chunk inspection files (purge stale files from previous runs)
        doc_sub = CHUNKS_DIR / doc_stem
        if doc_sub.exists():
            shutil.rmtree(doc_sub)
        doc_sub.mkdir(parents=True, exist_ok=True)
        for i, c in enumerate(chunks, 1):
            (doc_sub / f"chunk_{i:03d}.md").write_text(c, encoding="utf-8")

        elapsed = time.perf_counter() - t0
        print(f"  - [DONE] {doc_stem}: Created {len(chunks)} chunk(s) in {elapsed:.2f}s")

    # =========================================================================
    # PHASE 2.5: SEMANTIC NORMALIZATION (Optional) -> stores/normalized_chunks_store
    # =========================================================================
    if target_file:
        target_stem = Path(target_file).stem
        target_chunk_json = CHUNKS_DIR / f"{target_stem}.json"
        raw_chunk_files = [target_chunk_json] if target_chunk_json.exists() else []
    else:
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
            if doc_sub.exists():
                shutil.rmtree(doc_sub)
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

        md_raw_text = md_path.read_text(encoding="utf-8")
        doc_content_hash = compute_content_hash(md_raw_text)
        ingestion_run_id = generate_run_id()
        doc_version_id = generate_version_id(doc_content_hash, ingestion_run_id)

        doc_meta = {
            "doc_id": doc_stem,
            "version_id": doc_version_id,
            "content_hash": doc_content_hash,
            "ingestion_run_id": ingestion_run_id,
            "source": f"{doc_stem}.pdf",
            "original_filename": f"{doc_stem}.pdf",
            "tenant_id": tenant_id,
        }

        enriched_records = add_metadata_fn(chunk_strings, doc_metadata=doc_meta)

        with open(enriched_json, "w", encoding="utf-8") as f:
            json.dump(enriched_records, f, indent=2, ensure_ascii=False)

        elapsed = time.perf_counter() - t0
        print(f"  - [DONE] {doc_stem}: Enriched {len(enriched_records)} chunk(s) from [{source_type}] in {elapsed:.2f}s")

    # =========================================================================
    # PHASE 3.5: KNOWLEDGE GRAPH EXTRACTION (GraphRAG) -> stores/graph_store
    # =========================================================================
    if not skip_graph:
        print(f"\n[PHASE 3.5] Knowledge Graph Entity & Relation Extraction (GraphRAG)...")
        extract_kg_fn, KGCfg, GraphStoreCls, init_graph_db_fn = get_phase_kg()
        kg_cfg = KGCfg()

        for md_path in md_files:
            doc_stem = md_path.stem
            graph_json = GRAPH_DIR / f"{doc_stem}.json"
            enriched_json = ENRICHED_DIR / f"{doc_stem}.json"
            raw_json = CHUNKS_DIR / f"{doc_stem}.json"

            target_input = enriched_json if enriched_json.exists() else raw_json
            if not target_input.exists():
                continue

            if graph_json.exists() and not overwrite:
                print(f"  - [SKIP] {doc_stem} (Graph bundle already exists in graph_store)")
                continue

            t0 = time.perf_counter()
            with open(target_input, "r", encoding="utf-8") as f:
                chunk_data = json.load(f)

            print(f"  - [EXTRACTING GRAPH] {doc_stem} ({len(chunk_data)} chunks)...")
            graph_bundle = extract_kg_fn(
                chunks=chunk_data,
                doc_id=doc_stem,
                tenant_id=tenant_id,
                config=kg_cfg,
            )

            with open(graph_json, "w", encoding="utf-8") as f:
                json.dump(graph_bundle.model_dump(), f, indent=2, ensure_ascii=False)

            elapsed = time.perf_counter() - t0
            print(f"    [DONE] Extracted {len(graph_bundle.nodes)} entities and {len(graph_bundle.edges)} relationships in {elapsed:.2f}s")
    else:
        print("\n[PHASE 3.5] Knowledge Graph Extraction: SKIPPED via --skip-graph flag.")

    # =========================================================================
    # PHASE 5: VECTOR EMBEDDING -> stores/embed_store
    # =========================================================================
    if target_file:
        target_stem = Path(target_file).stem
        target_enriched = ENRICHED_DIR / f"{target_stem}.json"
        enriched_files = [target_enriched] if target_enriched.exists() else []
    else:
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
    if target_file:
        target_stem = Path(target_file).stem
        target_embed = EMBED_DIR / f"{target_stem}.json"
        embed_files = [target_embed] if target_embed.exists() else []
    else:
        embed_files = [f for f in EMBED_DIR.iterdir() if f.is_file() and f.suffix == ".json"]

    if not skip_storage and embed_files:
        print(f"\n[PHASE 6] Storage & PostgreSQL Indexing (HNSW Cosine + FTS GIN)...")
        try:
            PgVectorStore, init_db, DatabaseConfig = get_phase6_store()
            db_cfg = DatabaseConfig.from_env()

            # Attempt schema initialization via versioned migrations
            try:
                init_db(config=db_cfg)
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

    # =========================================================================
    # PHASE 6.5: KNOWLEDGE GRAPH STORAGE (PostgreSQL kg_nodes & kg_edges)
    # =========================================================================
    if target_file:
        target_stem = Path(target_file).stem
        target_graph = GRAPH_DIR / f"{target_stem}.json"
        graph_files = [target_graph] if target_graph.exists() else []
    else:
        graph_files = [f for f in GRAPH_DIR.iterdir() if f.is_file() and f.suffix == ".json"]

    if not skip_graph and graph_files:
        print(f"\n[PHASE 6.5] Knowledge Graph Storage & Relational Indexing...")
        try:
            extract_kg_fn, KGCfg, GraphStoreCls, init_graph_db_fn = get_phase_kg()
            init_graph_db_fn()
            g_store = GraphStoreCls()

            total_nodes = 0
            total_edges = 0
            from phase_kg.schemas import DocumentGraphBundle

            for gf in graph_files:
                with open(gf, "r", encoding="utf-8") as f:
                    bundle_data = json.load(f)
                bundle = DocumentGraphBundle(**bundle_data)
                t0 = time.perf_counter()
                n_count, e_count = g_store.ingest_graph_bundle(bundle)
                total_nodes += n_count
                total_edges += e_count
                elapsed = time.perf_counter() - t0
                print(f"  - [GRAPH STORED] {bundle.doc_id}: {n_count} node(s), {e_count} edge(s) in {elapsed:.2f}s")

            print(f"\n[SUCCESS] Phase 6.5 complete: {total_nodes} entities and {total_edges} relations indexed under tenant '{tenant_id}'.")
        except Exception as e:
            print(f"\n[GRAPH STORAGE WARNING] Could not store Knowledge Graph: {e}")
    else:
        print("\n[PHASE 6.5] Knowledge Graph Storage: SKIPPED or No graph files to insert.")

    # -------------------------------------------------------------------------
    # PHASE 6.9: INVALIDATE STALE TENANT CACHE (ON DOCUMENT UPDATE)
    # -------------------------------------------------------------------------
    if not skip_storage:
        try:
            from online.cache.semantic_cache import SemanticCacheManager
            cache_mgr = SemanticCacheManager()
            purged = cache_mgr.invalidate_tenant(tenant_id)
            if purged > 0:
                print(f"\n[CACHE INVALIDATION] Purged {purged} stale cache entry/entries for tenant '{tenant_id}'.")
        except Exception:
            pass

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
        "--skip-graph",
        action="store_true",
        help="Skip GraphRAG entity extraction and graph storage",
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
    parser.add_argument(
        "--measured",
        action="store_true",
        help="Execute measured ingestion with full telemetry, integrity checks, and report generation",
    )

    args = parser.parse_args()

    run_pipeline(
        target_file=args.file,
        fast_ingest=args.fast_ingest,
        skip_ingestion=args.skip_ingestion,
        skip_normalization=args.skip_normalization,
        skip_graph=args.skip_graph,
        skip_embedding=args.skip_embedding,
        skip_storage=args.skip_storage,
        overwrite=args.overwrite,
        tenant_id=args.tenant_id,
        measured=args.measured,
    )
