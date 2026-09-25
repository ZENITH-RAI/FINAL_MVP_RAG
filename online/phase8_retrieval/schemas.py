"""
Strongly typed data contracts for Hybrid Retrieval Engine (Dense + BM25 + Graph + RRF).
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

ChannelType = Literal["dense", "sparse", "hybrid", "graph"]


class HybridSearchResult(BaseModel):
    """
    Unified result item produced by the Hybrid Retrieval Engine.
    Represents a candidate document chunk with multi-channel provenance and RRF score.
    """
    chunk_id: str = Field(..., description="Unique chunk identifier, e.g. 'chunk_000015'")
    doc_id: str = Field(..., description="Source document identifier")
    tenant_id: str = Field(default="", description="Tenant partition identifier strictly guaranteeing multi-tenant scoping")
    version_id: Optional[str] = Field(default=None, description="Corpus document version identifier")
    chunk_index: int = Field(default=0, description="0-based sequence index within document")
    page: Optional[int] = Field(default=None, description="Page number within source document")
    section: Optional[str] = Field(default=None, description="Section or heading title")
    text: str = Field(..., description="Exact textual content of the chunk")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Arbitrary metadata dictionary")

    # Channel provenance & ranking
    dense_rank: Optional[int] = Field(default=None, description="1-based rank in vector search (or None)")
    sparse_rank: Optional[int] = Field(default=None, description="1-based rank in keyword search (or None)")
    graph_rank: Optional[int] = Field(default=None, description="1-based rank in graph traversal (or None)")
    dense_score: Optional[float] = Field(default=None, description="Cosine similarity score (0.0 to 1.0)")
    sparse_score: Optional[float] = Field(default=None, description="BM25 / ts_rank score")
    graph_score: Optional[float] = Field(default=None, description="Graph path score or edge weight")
    rrf_score: float = Field(..., description="Combined Reciprocal Rank Fusion score")
    source_channel: ChannelType = Field(..., description="Source attribution: 'dense', 'sparse', 'hybrid', or 'graph'")


class RetrievalStats(BaseModel):
    """Execution telemetry, candidate counts, and latency tracking across retrieval sub-phases."""
    embedding_latency_ms: float = 0.0
    dense_latency_ms: float = 0.0
    sparse_latency_ms: float = 0.0
    graph_latency_ms: float = 0.0
    fusion_latency_ms: float = 0.0
    db_total_latency_ms: float = 0.0
    total_latency_ms: float = 0.0

    # Candidate observability before and after filtering
    dense_candidates_raw_count: int = 0
    dense_candidates_filtered_count: int = 0
    dense_candidates_count: int = 0  # Backward compatibility alias
    sparse_candidates_raw_count: int = 0
    sparse_candidates_filtered_count: int = 0
    sparse_candidates_count: int = 0  # Backward compatibility alias
    graph_candidates_count: int = 0
    fused_results_count: int = 0

    # Channel weights used in RRF
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    graph_weight: float = 1.0

    # HNSW execution tuning
    hnsw_ef_search_used: Optional[int] = None
    hnsw_iterative_scan_used: Optional[str] = None

    # Channel availability & degradation
    dense_available: bool = True
    sparse_available: bool = True
    graph_available: bool = True
    retrieval_mode: str = "hybrid"  # "hybrid", "sparse_only", "dense_only", "failed"
    retrieval_mode_before_fallback: str = "hybrid"
    channel_degraded: bool = False
    channel_degraded_reason: Optional[str] = None

    # Granular Channel Candidate Observability: Initial vs Fallback
    initial_dense_candidates_count: int = 0
    initial_sparse_candidates_count: int = 0
    initial_graph_candidates_count: int = 0
    metadata_filtered_candidates_count: int = 0  # Total initial candidates matching active metadata filters

    fallback_dense_candidates_count: int = 0
    fallback_sparse_candidates_count: int = 0
    fallback_graph_candidates_count: int = 0
    final_fused_candidates_count: int = 0

    # Deliberate metadata filter fallback tracking
    fallback_triggered: bool = False
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    active_metadata_filters_before_fallback: Dict[str, Any] = Field(default_factory=dict)
    relaxed_metadata_filters_after_fallback: Dict[str, Any] = Field(default_factory=dict)

    # Graph traversal failure separation
    graph_traversal_failed: bool = False
    graph_error: Optional[str] = None
    graph_traversal_status: str = "not_executed"  # "success", "no_evidence_found", "traversal_failed", "not_executed"

    # Multi-subquery diagnostic telemetry
    subquery_telemetry: List[Dict[str, Any]] = Field(default_factory=list)


