"""
Strongly typed data contracts for Hybrid Retrieval Engine (Dense + BM25 + RRF).
"""

from typing import Any, Dict, Literal, Optional
from pydantic import BaseModel, Field

ChannelType = Literal["dense", "sparse", "hybrid"]


class HybridSearchResult(BaseModel):
    """
    Unified result item produced by the Hybrid Retrieval Engine.
    Represents a candidate document chunk with multi-channel provenance and RRF score.
    """
    chunk_id: str = Field(..., description="Unique chunk identifier, e.g. 'chunk_000015'")
    doc_id: str = Field(..., description="Source document identifier")
    chunk_index: int = Field(..., description="0-based sequence index within document")
    page: Optional[int] = Field(default=None, description="Page number within source document")
    section: Optional[str] = Field(default=None, description="Section or heading title")
    text: str = Field(..., description="Exact textual content of the chunk")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Arbitrary metadata dictionary")

    # Channel provenance & ranking
    dense_rank: Optional[int] = Field(default=None, description="1-based rank in vector search (or None)")
    sparse_rank: Optional[int] = Field(default=None, description="1-based rank in keyword search (or None)")
    dense_score: Optional[float] = Field(default=None, description="Cosine similarity score (0.0 to 1.0)")
    sparse_score: Optional[float] = Field(default=None, description="BM25 / ts_rank score")
    rrf_score: float = Field(..., description="Combined Reciprocal Rank Fusion score")
    source_channel: ChannelType = Field(..., description="Source attribution: 'dense', 'sparse', or 'hybrid'")


class RetrievalStats(BaseModel):
    """Execution telemetry and latency tracking."""
    embedding_latency_ms: float = 0.0
    dense_latency_ms: float = 0.0
    sparse_latency_ms: float = 0.0
    fusion_latency_ms: float = 0.0
    db_total_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    dense_candidates_count: int = 0
    sparse_candidates_count: int = 0
    fused_results_count: int = 0
    dense_weight: float = 1.0
    sparse_weight: float = 1.0

