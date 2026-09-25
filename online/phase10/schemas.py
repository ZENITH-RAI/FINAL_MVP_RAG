"""
Strongly typed data contracts for Grounded Generation and RAG Triad Evaluation.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class CitationItem(BaseModel):
    """
    Extracted and verified citation provenance for an individual factual assertion.
    Resolved deterministically against source-generated evidence records.
    """
    evidence_id: str = Field(default="EV-1", description="Cited evidence identifier, e.g. 'EV-1'")
    doc_id: str = Field(..., description="Document identifier cited, e.g. 'attention_is_all_you_need'")
    doc_name: Optional[str] = Field(default=None, description="Human-readable document title or filename where available")
    document_name: Optional[str] = Field(default=None, description="Alias for doc_name")
    chunk_id: Optional[str] = Field(default=None, description="Chunk identifier from evidence")
    page: Optional[int] = Field(default=None, description="Page number within source document")
    section: Optional[str] = Field(default=None, description="Section heading cited")
    quoted_excerpt: str = Field(default="", description="Exact verified excerpt from retrieved source context")
    quoted_snippet: str = Field(default="", description="Alias to quoted_excerpt for backward-compatibility")
    is_verified: bool = Field(default=True, description="True if verified against retrieved evidence")
    verification_state: str = Field(default="verified", description="Explicit verification status: 'verified' or 'unverified'")

    def __init__(self, **data):
        if "quoted_snippet" in data and not data.get("quoted_excerpt"):
            data["quoted_excerpt"] = data["quoted_snippet"]
        elif "quoted_excerpt" in data and not data.get("quoted_snippet"):
            data["quoted_snippet"] = data["quoted_excerpt"]
        if "document_name" in data and not data.get("doc_name"):
            data["doc_name"] = data["document_name"]
        elif "doc_name" in data and not data.get("document_name"):
            data["document_name"] = data["doc_name"]
        if "is_verified" in data and "verification_state" not in data:
            data["verification_state"] = "verified" if data["is_verified"] else "unverified"
        elif "verification_state" in data and "is_verified" not in data:
            data["is_verified"] = (data["verification_state"] == "verified")
        super().__init__(**data)


class DeterministicGroundingResult(BaseModel):
    """
    Deterministic citation and evidence provenance checks computed without LLM calls.
    """
    total_citations_found: int = 0
    valid_citations_count: int = 0
    rejected_citations_count: int = 0
    rejected_reasons: List[str] = Field(default_factory=list)
    has_sufficient_context: bool = True
    is_grounded: bool = True
    context_tokens_used: int = 0
    refusal_enforced: bool = False
    refusal_type: Optional[str] = None  # None, "valid_insufficient_evidence", or "validation_enforced_refusal"
    injection_detected: bool = False
    defense_action_taken: str = "none"

    # Claim-level grounding and cleanliness metrics (Fix 1)
    is_clean: bool = True
    output_cleanliness_status: str = "clean"  # "clean", "leakage_detected", "stray_citations_detected", "malformed_output", "duplicate_fragments_detected"
    total_factual_claims: int = 0
    cited_factual_claims: int = 0
    uncited_factual_claims: int = 0
    validation_failure_reasons: List[str] = Field(default_factory=list)


class RAGTriadScorecard(BaseModel):
    """
    Scorecard assessing RAG quality, separating deterministic evidence checks
    from supplementary model evaluations with explicit honest gate states.
    """
    faithfulness_score: Optional[float] = Field(
        default=None,
        description="Ratio of factual claims in answer supported by context [0.0 - 1.0]. Threshold: >= 0.90"
    )
    answer_relevance_score: Optional[float] = Field(
        default=None,
        description="Directness with which the answer addresses the user question [0.0 - 1.0]. Threshold: >= 0.85"
    )
    context_relevance_score: Optional[float] = Field(
        default=None,
        description="Proportion of admitted context chunks actually useful in answer [0.0 - 1.0]. Threshold: >= 0.70"
    )
    passed_quality_gate: bool = Field(
        default=False,
        description="True ONLY if deterministic checks pass and model evaluation (if available) passes"
    )
    quality_state: str = Field(
        default="unavailable",
        description="Explicit quality gate state: 'passed', 'failed', 'refusal', or 'unavailable'"
    )
    evaluator_available: bool = Field(
        default=False,
        description="Whether supplementary LLM evaluation was active and executed"
    )

    def __init__(self, **data):
        if "passed_quality_gate" in data and "quality_state" not in data:
            data["quality_state"] = "passed" if data["passed_quality_gate"] else "failed"
        super().__init__(**data)
    deterministic_validation: DeterministicGroundingResult = Field(
        default_factory=DeterministicGroundingResult,
        description="Deterministic evidence and citation validation metrics"
    )
    failure_reasons: List[str] = Field(
        default_factory=list,
        description="Clear failure reasons if quality gate is failed or unavailable"
    )
    reasoning: Optional[str] = Field(
        default=None,
        description="Diagnostic explanation of the evaluation scores"
    )


class PipelineTelemetry(BaseModel):
    """
    Operational diagnostic telemetry across all online phases: latency breakdown,
    queue wait times, channel status, candidate counts, degradation tracking,
    cancellation/timeout indicators, verified citations, and security safeguards.
    """
    request_id: str = ""
    queue_wait_ms: float = 0.0

    optimizer_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    dense_latency_ms: float = 0.0
    sparse_latency_ms: float = 0.0
    graph_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    eval_latency_ms: float = 0.0
    total_latency_ms: float = 0.0

    # Phase 9 Reranker Telemetry (Explicit & Decoupled from Retrieval Fallback)
    reranker_status: str = Field(default="executed", description="'executed', 'fallback', or 'skipped'")
    reranker_fallback_used: bool = Field(default=False, description="True ONLY if cross-encoder failed/timed out/degraded to RRF")
    reranker_fallback_reason: Optional[str] = Field(default=None, description="Reason cross-encoder reranking fell back")

    # Multi-Channel Retrieval & Degradation Telemetry
    channels_requested: List[str] = Field(default_factory=lambda: ["dense", "sparse", "graph"])
    channels_executed: List[str] = Field(default_factory=list)
    channels_unavailable: List[str] = Field(default_factory=list)
    retrieval_mode: str = "hybrid"  # "hybrid", "sparse_only", "dense_only", "cached", "short_circuit", "failed"
    retrieval_mode_before_fallback: str = "hybrid"
    is_degraded: bool = False
    degraded_reason: Optional[str] = None

    # Candidate Counts & Token Budgets
    dense_candidate_count: int = 0
    sparse_candidate_count: int = 0
    graph_candidate_count: int = 0
    fused_candidate_count: int = 0
    retained_candidate_count: int = 0
    retrieval_count: int = 0
    context_tokens_used: int = 0
    estimated_output_tokens: int = 0

    # Granular Channel Candidate Observability & Fallback Telemetry
    initial_dense_candidate_count: int = 0
    initial_sparse_candidate_count: int = 0
    initial_graph_candidate_count: int = 0
    metadata_filtered_candidate_count: int = 0
    fallback_dense_candidate_count: int = 0
    fallback_sparse_candidate_count: int = 0
    fallback_graph_candidate_count: int = 0
    final_fused_candidate_count: int = 0
    final_admitted_candidate_count: int = 0
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    active_metadata_filters: Dict[str, Any] = Field(default_factory=dict)
    relaxed_metadata_filters: Dict[str, Any] = Field(default_factory=dict)
    subquery_diagnostics: List[Dict[str, Any]] = Field(default_factory=list)


    # Resilience, Deadlines, Concurrency & Response Classification
    response_class: str = Field(
        default="grounded_answer",
        description="Categorical response outcome: grounded_answer, valid_refusal, validation_failure, dependency_failure, timeout, or cancelled_request"
    )
    retries: int = 0
    retry_count: int = 0
    timed_out: bool = False
    cancelled: bool = False
    phase_start_times: Dict[str, float] = Field(default_factory=dict)
    phase_durations_ms: Dict[str, float] = Field(default_factory=dict)

    # Phase 6.9 Pre-Retrieval Cache Telemetry
    cached: bool = False
    cache_hit_type: Optional[str] = None  # "exact" or "semantic"
    cache_similarity: Optional[float] = None

    # Citation & Quality Telemetry
    valid_citation_count: int = 0
    rejected_citation_count: int = 0
    quality_state: str = "unavailable"
    evaluator_available: bool = False

    # Claim-level and cleanliness telemetry
    total_factual_claims: int = 0
    cited_factual_claims: int = 0
    uncited_factual_claims: int = 0
    output_cleanliness_status: str = "clean"
    refusal_type: Optional[str] = None

    # Security & Prompt-Injection Safeguards Telemetry
    injection_detected: bool = False
    suspicious_chunk_ids: List[str] = Field(default_factory=list)
    risk_patterns_detected: List[str] = Field(default_factory=list)
    defense_action_taken: str = "none"  # "none", "isolated_flagged", "refused", "sanitized"
    answer_restricted: bool = False
    refusal_reason: Optional[str] = None

    # Multi-Turn Session Telemetry (Zero Raw History Leakage)
    session_id: Optional[str] = None
    is_multiturn: bool = False
    turn_index: Optional[int] = None
    history_turns_used: int = 0
    session_stale: bool = False
    session_version: Optional[int] = None


class RAGResponseBundle(BaseModel):
    """
    Official end-to-end response bundle returned to the user or caller application.
    """
    answer: str = Field(..., description="Generated text with standardized inline citation tags")
    citations: List[CitationItem] = Field(
        default_factory=list,
        description="Structured list of extracted citations parsed from answer"
    )
    is_refusal: bool = Field(
        default=False,
        description="True if the engine safely refused to answer due to missing or insufficient context"
    )
    response_class: str = Field(
        default="grounded_answer",
        description="Categorical response class: grounded_answer, valid_refusal, validation_failure, dependency_failure, timeout, or cancelled_request"
    )
    evaluation: RAGTriadScorecard = Field(
        ...,
        description="Automated RAG Triad evaluation metrics"
    )
    telemetry: PipelineTelemetry = Field(
        default_factory=PipelineTelemetry,
        description="Execution latency metrics across all online pipeline phases"
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Active conversation session ID, or None if executed statelessly"
    )
    turn_index: Optional[int] = Field(
        default=None,
        description="Sequential turn index in active conversation session"
    )
    session_stale: bool = Field(
        default=False,
        description="True if session was flagged stale due to corpus version change"
    )
    retrieved_chunks: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Admitted and reranked context chunks before generation"
    )
    grounding: Optional[DeterministicGroundingResult] = Field(
        default=None,
        description="Deterministic claim-level and citation verification result"
    )

    def __init__(self, **data):
        # Synchronize response_class with telemetry if provided
        if "telemetry" in data and hasattr(data["telemetry"], "response_class"):
            if "response_class" not in data or data["response_class"] == "grounded_answer":
                data["response_class"] = data["telemetry"].response_class
        elif "telemetry" in data and isinstance(data["telemetry"], dict) and "response_class" in data["telemetry"]:
            if "response_class" not in data or data["response_class"] == "grounded_answer":
                data["response_class"] = data["telemetry"]["response_class"]
        elif "response_class" in data and "telemetry" in data and hasattr(data["telemetry"], "response_class"):
            data["telemetry"].response_class = data["response_class"]
        super().__init__(**data)
