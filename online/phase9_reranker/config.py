"""
Configuration for Cross-Encoder Reranker and Context Budgeting.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Optional


@dataclass
class RerankerConfig:
    """
    Configuration parameters for local ONNX Cross-Encoder and Context Budgeting.
    """
    model_name: str = "ms-marco-MiniLM-L-12-v2"
    cache_dir: Optional[str] = field(
        default_factory=lambda: str(Path(__file__).resolve().parent / "model_cache")
    )
    default_score_threshold: float = field(
        default_factory=lambda: float(os.getenv("RAG_RERANKER_SCORE_THRESHOLD", "0.05"))
    )
    fallback_score_threshold: float = field(
        default_factory=lambda: float(os.getenv("RAG_RERANKER_FALLBACK_SCORE_THRESHOLD", "0.01"))
    )
    min_rrf_score_threshold: float = field(
        default_factory=lambda: float(os.getenv("RAG_MIN_RRF_SCORE_THRESHOLD", "0.005"))
    )
    max_jaccard_overlap: float = field(
        default_factory=lambda: float(os.getenv("RAG_MAX_JACCARD_OVERLAP", "0.65"))
    )
    allow_deliberate_fallback: bool = field(
        default_factory=lambda: os.getenv("RAG_ALLOW_DELIBERATE_FALLBACK", "true").lower() in ("1", "true", "yes")
    )
    default_top_n: int = field(
        default_factory=lambda: int(os.getenv("RAG_CONTEXT_TOP_N", "7"))
    )
    max_input_candidates: int = field(
        default_factory=lambda: int(os.getenv("RAG_RERANKER_MAX_INPUT_CANDIDATES", "8"))
    )
    max_passage_chars: int = field(
        default_factory=lambda: int(os.getenv("RAG_RERANKER_MAX_PASSAGE_CHARS", "4000"))
    )
    rerank_deadline_s: float = field(
        default_factory=lambda: float(os.getenv("RAG_RERANK_DEADLINE_S", "10.0"))
    )
    batch_size: int = 8
    default_max_context_tokens: int = field(
        default_factory=lambda: int(os.getenv("RAG_MAX_CONTEXT_TOKENS", "2500"))
    )
    enable_window_expansion: bool = field(
        default_factory=lambda: os.getenv("RAG_ENABLE_WINDOW_EXPANSION", "true").lower() in ("1", "true", "yes")
    )

