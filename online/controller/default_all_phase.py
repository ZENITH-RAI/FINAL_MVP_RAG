"""
Authoritative Production Defaults and Master Configuration Controller for Online RAG Pipeline.

Mirrors the enterprise control pattern from the offline phase, setting deterministic
defaults for Phase 7 (Query Optimizer), Phase 8 (Hybrid Retrieval), Phase 9 (Reranker & Budgeting),
and Phase 10 (Grounded Generation & Triad Evaluation).
"""

import json
import os
from pathlib import Path
from typing import Optional

try:
    from .phase_controls import (
        CacheControls,
        Phase7Controls,
        Phase8Controls,
        Phase9Controls,
        Phase10Controls,
        OnlinePipelineController,
    )
except ImportError:
    from phase_controls import (
        CacheControls,
        Phase7Controls,
        Phase8Controls,
        Phase9Controls,
        Phase10Controls,
        OnlinePipelineController,
    )


# ==============================================================================
# AUTHORITATIVE PRODUCTION DEFAULTS & ARCHITECTURAL RATIONALE
# ==============================================================================

# Phase 6.9 Defaults: PostgreSQL Semantic Pre-Retrieval Caching
DEFAULT_CACHE = CacheControls(
    enabled=True,                                # Sub-15ms semantic pre-retrieval cache gate
    similarity_threshold=0.95,                   # Strict cosine similarity cutoff (>=95%)
    ttl_seconds=86400,                           # 24 hours TTL per cached response
    cache_refusals=False,                        # Never cache missing-context refusals
)

# Phase 7 Defaults: Query Understanding, Rewriting & Metadata Filter Extraction
DEFAULT_PHASE_7 = Phase7Controls(
    model_name="gemini-3.6-flash",               # Gemini 3.6 Flash
    fallback_model_name="gemini-3-flash-preview",
    temperature=0.0,                             # Zero-temperature for strict deterministic routing
    timeout_seconds=1.5,                         # Bounded SLA cutoff
    max_retries=1,                               # Fast failure path to prevent user-facing hangs
    enable_fast_path=True,                       # Sub-1ms regex fast path for greetings/chitchat
    lru_cache_size=1024,                         # In-memory LRU cache capacity
    max_history_turns=5,                         # 5 conversational turns for coreference resolution
)

# Phase 8 Defaults: Enterprise Hybrid Retrieval (Dense + Sparse + RRF)
DEFAULT_PHASE_8 = Phase8Controls(
    database_engine="postgresql",                # Enterprise ACID storage with pgvector
    database_name="Ragstore",                    # Target PostgreSQL database
    table_name="document_chunks",                # Target chunks table
    embedding_model="models/gemini-embedding-001", # Official Google Gemini embedding model
    embedding_dimension=768,                     # Matches Phase 4 offline vector dimension
    task_type="RETRIEVAL_QUERY",                 # Asymmetric query embedding task
    distance_metric="vector_cosine_ops",         # Cosine distance operator (<=>)
    hnsw_ef_search=100,                          # Logarithmic proximity graph exploration depth
    candidate_pool_size=50,                      # 50 candidates fetched per channel to maximize overlap
    top_k=20,                                    # 20 fused candidates sent to Phase 9 reranker
    rrf_k=60,                                    # Cormack RRF smoothing constant (k=60)
    default_tenant_id="nepal_ai_corp",           # Strict tenant isolation scope
)

# Phase 9 Defaults: Cross-Encoder Reranker & Context Token Budgeting
DEFAULT_PHASE_9 = Phase9Controls(
    reranker_model="ms-marco-MiniLM-L-12-v2",    # Local ONNX cross-encoder (~65ms CPU execution)
    cache_dir="model_cache",                     # Model artifact cache location
    default_top_n=7,                             # Admitting 7 chunks ensures high-recall table and empirical evidence
    default_max_context_tokens=3500,             # Clamped dynamic token budget ceiling
    default_score_threshold=0.0001,              # Noise reduction floor
    min_relevance_score=0.00005,                 # Anti-hallucination minimum top relevance score
    min_tokens=50,                               # Minimum token density for sufficiency
)

# Phase 10 Defaults: Grounded Generation & RAG Triad Evaluation
DEFAULT_PHASE_10 = Phase10Controls(
    generator_model=os.getenv("GEMINI_GENERATION_MODEL", "gemini-3.6-flash"),
    eval_model=os.getenv("GEMINI_EVAL_MODEL", "gemini-3.6-flash"),
    temperature=0.0,                             # Zero-temperature strictly enforces grounding
    faithfulness_threshold=0.90,                 # >=90% of factual claims must be supported by context
    answer_relevance_threshold=0.85,             # >=85% direct answer alignment to user intent
    context_relevance_threshold=0.40,            # Context utilization efficiency floor
    enable_evaluation=True,                      # Active online RAG Triad scorecard audit
    default_refusal_message=(
        "I cannot find sufficient factual information in the provided documents to answer your question regarding {topic}."
    ),
    citation_format="inline_bracket",            # [Doc: {doc_id} | Page: {page} | Section: {section}]
)


def get_default_config() -> OnlinePipelineController:
    """
    Returns a fresh, independent instance of the complete default online pipeline configuration.
    """
    return OnlinePipelineController(
        cache=CacheControls(**DEFAULT_CACHE.__dict__),
        phase7=Phase7Controls(**DEFAULT_PHASE_7.__dict__),
        phase8=Phase8Controls(**DEFAULT_PHASE_8.__dict__),
        phase9=Phase9Controls(**DEFAULT_PHASE_9.__dict__),
        phase10=Phase10Controls(**DEFAULT_PHASE_10.__dict__),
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
    print("=" * 72)
    print(" PRODUCTION RAG: AUTHORITATIVE ONLINE PIPELINE CONTROL CENTER")
    print("=" * 72)
    print(f"Exported clean JSON reference to: {json_path}")
    print("\nAuthoritative Production Defaults Summary by Phase:")
    print(f" • Phase 7 (Optimizer):   Model={DEFAULT_PHASE_7.model_name}, Temp={DEFAULT_PHASE_7.temperature}, Timeout={DEFAULT_PHASE_7.timeout_seconds}s, Cache={DEFAULT_PHASE_7.lru_cache_size}")
    print(f" • Phase 8 (Hybrid Search):DB={DEFAULT_PHASE_8.database_name}, Pool={DEFAULT_PHASE_8.candidate_pool_size}, Top-K={DEFAULT_PHASE_8.top_k}, RRF k={DEFAULT_PHASE_8.rrf_k}, Tenant={DEFAULT_PHASE_8.default_tenant_id}")
    print(f" • Phase 9 (Reranker):    Model={DEFAULT_PHASE_9.reranker_model}, Top-N={DEFAULT_PHASE_9.default_top_n}, Budget={DEFAULT_PHASE_9.default_max_context_tokens} tokens, ScoreFloor={DEFAULT_PHASE_9.default_score_threshold}")
    print(f" • Phase 10 (Gen & Eval): GenModel={DEFAULT_PHASE_10.generator_model}, Faithfulness>={DEFAULT_PHASE_10.faithfulness_threshold}, AnsRel>={DEFAULT_PHASE_10.answer_relevance_threshold}, CtxRel>={DEFAULT_PHASE_10.context_relevance_threshold}")
    print("=" * 72)
