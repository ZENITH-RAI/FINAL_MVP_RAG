"""
Strongly typed data contracts for Cross-Encoder Reranking and Context Assembly.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class RerankedChunk(BaseModel):
    """
    Candidate chunk re-scored by the cross-encoder and admitted into the token budget.
    """
    chunk_id: str = Field(..., description="Unique chunk identifier, e.g. 'chunk_000015'")
    doc_id: str = Field(..., description="Source document identifier")
    page: Optional[int] = Field(default=None, description="Source page number")
    section: Optional[str] = Field(default=None, description="Section or heading title")
    text: str = Field(..., description="Exact chunk textual content")
    rerank_score: float = Field(..., description="Cross-encoder relevance score normalized to [0.0, 1.0]")
    original_rrf_rank: int = Field(..., description="1-based rank position from Phase 8 RRF candidate list")
    token_count: int = Field(..., description="Exact token count from Phase 3 pre-computed metadata")
    is_expanded: bool = Field(default=False, description="Whether this chunk was expanded using adjacent neighbor chunks")


class ContextAssemblyBundle(BaseModel):
    """
    Complete context assembly bundle delivered to downstream generation LLM.
    Guarantees strict token budgeting and structured citation provenance.
    """
    reranked_chunks: List[RerankedChunk] = Field(
        default_factory=list,
        description="Top-N winning chunks admitted within the token budget"
    )
    assembled_context: str = Field(
        default="",
        description="Clean, formatted context block with structured citation anchors"
    )
    total_tokens_used: int = Field(
        default=0,
        description="Sum of token counts across all admitted chunks (guaranteed <= max_context_tokens)"
    )
    tokens_remaining: int = Field(
        default=0,
        description="Remaining token budget capacity"
    )
    has_sufficient_context: bool = Field(
        default=True,
        description="False if all retrieved candidates fell below the relevance score cutoff"
    )
    expanded_chunks_count: int = Field(
        default=0,
        description="Number of chunks whose context was expanded via Small-to-Big expansion"
    )
    rerank_latency_ms: float = Field(
        default=0.0,
        description="Execution latency of the cross-encoder reranker and context assembler in milliseconds"
    )

