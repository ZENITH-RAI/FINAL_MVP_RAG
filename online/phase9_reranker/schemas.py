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
    version_id: Optional[str] = Field(default=None, description="Source document version identifier")
    chunk_index: Optional[int] = Field(default=None, description="Sequence index within document")
    page: Optional[int] = Field(default=None, description="Source page number")
    section: Optional[str] = Field(default=None, description="Section or heading title")
    text: str = Field(..., description="Exact chunk textual content")
    rerank_score: Optional[float] = Field(default=None, description="Cross-encoder relevance score normalized to [0.0, 1.0], or None if fell back to fused order")
    dense_score: Optional[float] = Field(default=None, description="Cosine similarity score from vector search")
    sparse_score: Optional[float] = Field(default=None, description="BM25 / ts_rank score from lexical search")
    graph_score: Optional[float] = Field(default=None, description="Graph path score or edge weight")
    rrf_score: Optional[float] = Field(default=None, description="Reciprocal Rank Fusion score")
    original_rrf_rank: int = Field(..., description="1-based rank position from Phase 8 RRF candidate list")
    token_count: int = Field(..., description="Exact token count from Phase 3 pre-computed metadata")
    is_expanded: bool = Field(default=False, description="Whether this chunk was expanded using adjacent neighbor chunks")
    is_suspicious: bool = Field(default=False, description="Whether prompt injection or adversarial patterns were detected")
    risk_score: float = Field(default=0.0, description="Assessed adversarial risk score [0.0 - 1.0]")
    risk_flags: List[str] = Field(default_factory=list, description="Adversarial pattern categories detected")
    action_taken: str = Field(default="allowed", description="Defense action taken: allowed, isolated_flagged, quarantined_refusal")
    is_fallback: bool = Field(default=False, description="Whether this chunk was admitted via deliberate fallback policy")
    doc_name: Optional[str] = Field(default=None, description="Human-readable document title or filename")
    document_name: Optional[str] = Field(default=None, description="Alias for doc_name")
    prev_text: Optional[str] = Field(default=None, description="Adjacent previous chunk text if expanded")
    next_text: Optional[str] = Field(default=None, description="Adjacent next chunk text if expanded")
    expanded_text: Optional[str] = Field(default=None, description="Separate assembled context representation preserving original text")


class EvidenceItem(BaseModel):
    """
    Structured, verifiable evidence record for an admitted context passage.
    """
    evidence_id: str = Field(..., description="Unique source-generated evidence identifier (e.g. 'EV-1')")
    tenant_id: str = Field(..., description="Tenant partition identifier")
    doc_id: str = Field(..., description="Source document identifier")
    doc_name: Optional[str] = Field(default=None, description="Human-readable document title or filename")
    document_name: Optional[str] = Field(default=None, description="Alias for doc_name")
    version_id: Optional[str] = Field(default=None, description="Source document version identifier")
    chunk_id: str = Field(..., description="Chunk identifier (e.g. 'chunk_000015')")
    chunk_index: Optional[int] = Field(default=None, description="Sequence index of chunk in document")
    page: Optional[int] = Field(default=None, description="Source page number")
    section: Optional[str] = Field(default=None, description="Section heading")
    source_text: str = Field(..., description="Exact source passage text admitted into prompt")
    source_hash: str = Field(..., description="SHA-256 fingerprint of the source text")
    source_offset_start: int = Field(default=0, description="Start character offset in assembled context")
    source_offset_end: int = Field(default=0, description="End character offset in assembled context")
    rerank_score: Optional[float] = Field(default=None, description="Cross-encoder relevance score")
    rrf_score: Optional[float] = Field(default=None, description="RRF retrieval score")
    dense_score: Optional[float] = Field(default=None, description="Dense vector similarity score")
    sparse_score: Optional[float] = Field(default=None, description="Sparse keyword score")
    graph_score: Optional[float] = Field(default=None, description="Graph path score or edge weight")
    is_suspicious: bool = Field(default=False, description="Whether prompt injection or adversarial patterns were detected")
    risk_flags: List[str] = Field(default_factory=list, description="Adversarial pattern categories detected")


class ContextAssemblyBundle(BaseModel):
    """
    Complete context assembly bundle delivered to downstream generation LLM.
    Guarantees strict token budgeting, structured citation provenance, and prompt-injection safeguards.
    """
    reranked_chunks: List[RerankedChunk] = Field(
        default_factory=list,
        description="Top-N winning chunks admitted within the token budget"
    )
    assembled_context: str = Field(
        default="",
        description="Clean, formatted context block with structured citation anchors"
    )
    evidence_items: List[EvidenceItem] = Field(
        default_factory=list,
        description="Structured evidence records for all admitted passages"
    )
    evidence_map: Dict[str, EvidenceItem] = Field(
        default_factory=dict,
        description="Fast lookup mapping evidence_id -> EvidenceItem"
    )
    graph_triples: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Structured Knowledge Graph relational triples for multi-hop reasoning"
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
        description="False if all retrieved candidates fell below the relevance score cutoff or were quarantined"
    )
    is_degraded_state: bool = Field(
        default=False,
        description="True if no candidates met standard threshold or context is degraded"
    )
    fallback_admitted: bool = Field(
        default=False,
        description="True if deliberate fallback admission occurred"
    )
    admission_mode: str = Field(
        default="standard",
        description="Admission mode: 'standard', 'fallback', or 'insufficient_context'"
    )
    rejection_reason: Optional[str] = Field(
        default=None,
        description="Reason why context was rejected or degraded"
    )
    expanded_chunks_count: int = Field(
        default=0,
        description="Number of chunks whose context was expanded via Small-to-Big expansion"
    )
    rerank_latency_ms: float = Field(
        default=0.0,
        description="Execution latency of the cross-encoder reranker and context assembler in milliseconds"
    )
    has_suspicious_content: bool = Field(
        default=False,
        description="True if any admitted chunk had adversarial or prompt-injection patterns"
    )
    suspicious_chunk_ids: List[str] = Field(
        default_factory=list,
        description="IDs of chunks flagged with suspicious patterns"
    )
    risk_patterns_detected: List[str] = Field(
        default_factory=list,
        description="All unique adversarial pattern labels detected across admitted context"
    )
    defense_action: str = Field(
        default="none",
        description="Context-level defense action taken: none, isolated_flagged, refused"
    )

