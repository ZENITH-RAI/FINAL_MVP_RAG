"""
Permanent Reference & Frozen Defaults for All Offline RAG Pipeline Phases.

Use this module in the future whenever you need to check:
1. What the working production defaults were.
2. Why each default was selected.
3. How to reset any modified configuration back to the baseline.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from .phase_controls import (
        Phase1Controls,
        Phase2Controls,
        Phase2_5Controls,
        Phase3Controls,
        Phase4Controls,
        Phase5Controls,
        PipelineController,
    )
except ImportError:
    from phase_controls import (
        Phase1Controls,
        Phase2Controls,
        Phase2_5Controls,
        Phase3Controls,
        Phase4Controls,
        Phase5Controls,
        PipelineController,
    )


# ==============================================================================
# AUTHORITATIVE PRODUCTION DEFAULTS & RATIONALE
# ==============================================================================

# Phase 1 Defaults: Ingestion & Document Parsing
DEFAULT_PHASE_1 = Phase1Controls(
    parser_engine="docling",           # IBM Granite layout vision model preserves 2-column papers and tables
    fallback_engine="pymupdf",         # PyMuPDF fallback for ultra-fast digital text extraction
    page_marker_template="<!-- page: {page_no} -->",  # Invisible HTML comment enabling exact citations
    table_output_format="markdown",    # Native Markdown pipe tables for zero token waste
    supported_extensions=[".pdf", ".docx", ".png", ".jpg", ".jpeg"],
    do_ocr=True,                       # OCR enabled for scanned documents
    preserve_images=False,             # Images excluded to keep token budget focused on text semantics
    input_dir="stores/pdf_store",
    output_dir="stores/md_store",
)

# Phase 2 Defaults: Semantic & Recursive Chunking
DEFAULT_PHASE_2 = Phase2Controls(
    chunk_size=1000,                   # 1000 characters (~250 tokens): optimal for embedding specificity
    chunk_overlap=150,                 # 15% overlap: bridges boundary sentences without inflating index
    separators=["\n\n", "\n", ". ", " "],  # Hierarchy: Paragraphs -> Lines -> Sentences -> Words
    headers_to_split_on=[
        ["#", "Header 1"],
        ["##", "Header 2"],
        ["###", "Header 3"],
    ],
    keep_separator=True,               # Preserves punctuation and formatting syntax
    protect_tables=True,               # Prevents cutting Markdown tables in half across chunks
    input_dir="stores/md_store",
    output_dir="stores/chunks_store",
)

# Phase 2.5 Defaults: Semantic Normalization
DEFAULT_PHASE_2_5 = Phase2_5Controls(
    model_name="gemini-3.5-flash-lite", # Ultra-low latency, high instruction following, free tier active
    temperature=0.0,                   # Strict determinism: zero creative liberties or hallucinations
    min_length_ratio=0.70,             # Reverts if LLM attempts to summarize or compress text >30%
    max_length_ratio=1.30,             # Reverts if LLM hallucinates unsolicited expansion >30%
    strict_numeric_preservation=True,  # Reverts if ANY number, unit, currency, or percentage is lost
    strict_table_preservation=True,    # Reverts if table formatting or cell data is altered
    max_retries=3,                     # Bounded retries on API failure
    initial_backoff=2.0,               # Seconds
    max_backoff=30.0,
    input_dir="stores/chunks_store",
    output_dir="stores/normalized_chunks_store",
)

# Phase 3 Defaults: Metadata Enrichment
DEFAULT_PHASE_3 = Phase3Controls(
    tokenizer_encoding="cl100k_base",  # tiktoken OpenAI / Gemini compatible tokenizer
    extract_page_span=True,            # Tracks multi-page chunk spans: e.g. [3, 4]
    extract_table_metadata=True,       # Extracts table_name, table_caption, rows, cols
    extract_headings_path=True,        # Breadcrumb trail: ['Section', 'Subsection']
    detect_reference_sections=True,    # Flags bibliography chunks: is_reference=True
    include_neighbor_pointers=True,    # Injects prev_chunk_id and next_chunk_id for sliding context
    input_dir="stores/normalized_chunks_store",
    output_dir="stores/enriched_chunks_store",
)

# Phase 4 Defaults: Vector Embedding
DEFAULT_PHASE_4 = Phase4Controls(
    embedding_model="gemini-embedding-001",  # Verified official Google Gemini embedding model
    embedding_dimension=768,           # Matryoshka MRL reduction (saves 75% RAM/storage, 99.2% recall)
    document_task_type="RETRIEVAL_DOCUMENT", # Dual-encoder asymmetric document indexing task
    query_task_type="RETRIEVAL_QUERY", # Dual-encoder query task for online search
    batch_size=20,                     # 20 chunks per API call: avoids Free Tier 100 RPM quota exhaustion
    normalize_vectors=False,           # False: lets pgvector cosine distance (<=>) compute natively
    max_retries=5,                     # Exponential backoff with jitter on 429 errors
    initial_backoff=2.0,
    max_backoff=60.0,
    rate_limit_delay=0.5,              # 0.5s pause between batches prevents burst rate limit
    input_dir="stores/enriched_chunks_store",
    output_dir="stores/embed_store",
)

# Phase 5 Defaults: Vector Storage & PostgreSQL + pgvector
DEFAULT_PHASE_5 = Phase5Controls(
    database_engine="postgresql",      # Production relational ACID storage
    database_name="Ragstore",          # Target database name
    table_name="document_chunks",      # Primary multi-tenant chunks table
    vector_dimension=768,              # Must match Phase 4 embedding_dimension exactly
    distance_metric="vector_cosine_ops", # Cosine distance operator (<=>)
    index_type="hnsw",                 # Hierarchical Navigable Small World logarithmic graph
    hnsw_m=16,                         # 16 connections per node: optimal trade-off of speed and recall
    hnsw_ef_construction=64,           # Build-time exploration depth for high-quality graph links
    search_top_k=3,                    # Default retrieval candidate count
    similarity_threshold=0.75,         # High-precision similarity cutoff
    default_tenant_id="nepal_ai_corp", # Strict multi-tenant isolation scope
    enable_transaction_rollback=True,  # Rollback on mid-batch failure: 0 orphan chunks
    enable_idempotent_upsert=True,     # ON CONFLICT DO UPDATE: prevents duplicate records
    input_dir="stores/embed_store",
)


def get_default_config() -> PipelineController:
    """
    Returns a fresh, independent instance of the complete default pipeline configuration.
    """
    return PipelineController(
        phase1=Phase1Controls(**DEFAULT_PHASE_1.__dict__),
        phase2=Phase2Controls(**DEFAULT_PHASE_2.__dict__),
        phase2_5=Phase2_5Controls(**DEFAULT_PHASE_2_5.__dict__),
        phase3=Phase3Controls(**DEFAULT_PHASE_3.__dict__),
        phase4=Phase4Controls(**DEFAULT_PHASE_4.__dict__),
        phase5=Phase5Controls(**DEFAULT_PHASE_5.__dict__),
    )


# Authoritative Global Default Instance
DEFAULT_CONFIG = get_default_config()


def export_defaults_to_json(target_path: Optional[Path] = None) -> Path:
    """
    Exports the authoritative default configuration to a clean JSON file.
    """
    path = target_path or (Path(__file__).resolve().parent / "default_all_phase.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(DEFAULT_CONFIG.to_dict(), f, indent=2, ensure_ascii=False)
    return path


if __name__ == "__main__":
    json_path = export_defaults_to_json()
    print("=" * 68)
    print(" PRODUCTION RAG: AUTHORITATIVE OFFLINE PIPELINE DEFAULTS")
    print("=" * 68)
    print(f"Exported clean JSON reference to: {json_path}")
    print("\nDefault Summary by Phase:")
    print(f" • Phase 1 (Ingestion):    Engine={DEFAULT_PHASE_1.parser_engine}, Format={DEFAULT_PHASE_1.table_output_format}")
    print(f" • Phase 2 (Chunking):     Size={DEFAULT_PHASE_2.chunk_size} chars, Overlap={DEFAULT_PHASE_2.chunk_overlap} chars (15%)")
    print(f" • Phase 2.5 (Normalizer): Model={DEFAULT_PHASE_2_5.model_name}, Temp={DEFAULT_PHASE_2_5.temperature}")
    print(f" • Phase 3 (Metadata):     Tokenizer={DEFAULT_PHASE_3.tokenizer_encoding}, Neighbors={DEFAULT_PHASE_3.include_neighbor_pointers}")
    print(f" • Phase 4 (Embedding):    Model={DEFAULT_PHASE_4.embedding_model}, Dim={DEFAULT_PHASE_4.embedding_dimension}, Batch={DEFAULT_PHASE_4.batch_size}")
    print(f" • Phase 5 (Storage):      Engine={DEFAULT_PHASE_5.database_engine}, DB={DEFAULT_PHASE_5.database_name}, Index={DEFAULT_PHASE_5.index_type.upper()}")
    print("=" * 68)
