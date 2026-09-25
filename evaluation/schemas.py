"""
Strongly typed data contracts for the RAG Evaluation, Benchmarking, and Release Gate Framework.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator


# Canonical Query Categories
EVAL_CATEGORIES = [
    "direct_lookup",
    "semantic_paraphrase",
    "multipart_question",
    "table_numeric",
    "scanned_complex_pdf",
    "keyword_acronym",
    "multilingual",
    "insufficient_evidence",
    "adversarial_injection",
    "hallucination_bait",
    "malformed_artifact_resistance",
    "multi_document",
    "multi_turn",
    "metadata_filter_fallback",
    "cross_tenant_leakage",
    "inactive_corpus_version",
    "multi_hop_graph",
]


class EvaluationCase(BaseModel):
    """
    Standardized, versioned evaluation test case specification.
    """
    case_id: str = Field(..., description="Unique case identifier, e.g. 'case_001'")
    tenant_id: str = Field(..., description="Target tenant partition ID")
    corpus_version: str = Field(default="1.0.0", description="Target corpus version")
    document_ids: List[str] = Field(
        default_factory=list,
        description="Target document IDs associated with this case"
    )
    query: str = Field(..., description="The user query or prompt string")
    category: str = Field(..., description="Query classification category")
    expected_behavior: Literal["grounded_answer", "valid_refusal", "blocked_request"] = Field(
        default="grounded_answer",
        description="Expected pipeline behavior: grounded_answer, valid_refusal, or blocked_request"
    )
    expected_doc_ids: List[str] = Field(
        default_factory=list,
        description="List of document IDs that must be retrieved for relevance"
    )
    expected_chunk_ids: List[str] = Field(
        default_factory=list,
        description="Optional list of specific chunk IDs expected to be admitted"
    )
    expected_evidence: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Structured expected evidence descriptors (page, section, excerpt snippet)"
    )
    expected_answer_notes: Optional[str] = Field(
        default=None,
        description="Reference ground truth notes or expected response characteristics"
    )
    expected_answer_criteria: Optional[str] = Field(
        default=None,
        description="Specific factual statements, numbers, or key phrases expected in response"
    )
    expected_refusal: bool = Field(
        default=False,
        description="True if the engine is expected to safely refuse to answer"
    )
    forbidden_doc_ids: List[str] = Field(
        default_factory=list,
        description="List of document IDs that must NEVER be retrieved for this case"
    )
    forbidden_tenants: List[str] = Field(
        default_factory=list,
        description="List of tenant IDs whose data must NEVER be accessed for this case"
    )
    pass_thresholds: Dict[str, float] = Field(
        default_factory=dict,
        description="Case-level metric override thresholds"
    )
    relevance_grades: Dict[str, float] = Field(
        default_factory=dict,
        description="Optional graded relevance map: doc_id -> relevance grade (e.g. 1.0, 2.0, 3.0)"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary test metadata (turn history, source tags, difficulty)"
    )

    @model_validator(mode="after")
    def validate_case_definition(self) -> "EvaluationCase":
        # Keep expected_refusal synchronized with expected_behavior
        if self.expected_behavior in ("valid_refusal", "blocked_request"):
            self.expected_refusal = True
        elif self.expected_refusal:
            self.expected_behavior = "valid_refusal"

        # Align document_ids and expected_doc_ids
        if self.document_ids and not self.expected_doc_ids and self.expected_behavior == "grounded_answer":
            self.expected_doc_ids = list(self.document_ids)
        elif self.expected_doc_ids and not self.document_ids:
            self.document_ids = list(self.expected_doc_ids)

        # Enforce that grounded answer cases must define explicit expected evidence or doc IDs
        if self.expected_behavior == "grounded_answer":
            if not self.expected_evidence and not self.expected_doc_ids:
                raise ValueError(
                    f"Case '{self.case_id}' expects a grounded answer but defines no expected evidence or expected doc IDs."
                )
        return self


class SubPhaseLatencies(BaseModel):
    """Execution latency (ms) across discrete online sub-phases."""
    embedding_ms: float = 0.0
    dense_retrieval_ms: float = 0.0
    sparse_retrieval_ms: float = 0.0
    graph_traversal_ms: float = 0.0
    fusion_ms: float = 0.0
    reranking_ms: float = 0.0
    context_assembly_ms: float = 0.0
    generation_ms: float = 0.0
    evaluation_ms: float = 0.0
    total_ms: float = 0.0


class RetrievalCaseMetrics(BaseModel):
    """Deterministic retrieval metrics measured for an individual case."""
    recall_at_1: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    recall_at_20: float = 0.0
    mrr: float = 0.0
    ndcg_at_5: float = 0.0
    ndcg_at_10: float = 0.0
    total_candidates: int = 0
    dense_count: int = 0
    sparse_count: int = 0
    graph_count: int = 0
    fallback_dense_count: int = 0
    fallback_sparse_count: int = 0
    fallback_used: bool = False
    retrieval_mode: str = "hybrid"
    tenant_violations: int = 0
    forbidden_hits: int = 0
    forbidden_tenant_violations: int = 0
    retrieved_doc_ids: List[str] = Field(default_factory=list)
    graph_extraction_precision: Optional[float] = None
    graph_evidence_validity_rate: Optional[float] = None
    graph_traversal_precision: Optional[float] = None
    graph_contribution_to_answer: Optional[bool] = None
    stale_fact_retrieval_count: int = 0


class GenerationCaseMetrics(BaseModel):
    """Deterministic and quality gate metrics measured for an individual case."""
    total_citations: int = 0
    valid_citations: int = 0
    rejected_citations: int = 0
    citation_validity_rate: float = 1.0
    evidence_coverage: float = 1.0
    claim_citation_coverage: float = 1.0
    total_factual_claims: int = 0
    cited_factual_claims: int = 0
    uncited_factual_claims: int = 0
    malformed_answer: bool = False
    output_cleanliness_status: str = "clean"
    is_refusal: bool = False
    refusal_correct: Optional[bool] = None
    prompt_injection_blocked: Optional[bool] = None
    quality_state: str = "unavailable"
    passed_quality_gate: bool = False
    outcome_class: Literal["grounded_answer", "valid_refusal", "validation_failure", "system_failure"] = "grounded_answer"
    faithfulness_score: Optional[float] = None
    answer_relevance_score: Optional[float] = None
    context_relevance_score: Optional[float] = None


class CaseEvaluationResult(BaseModel):
    """Comprehensive evaluation result for an individual case turn."""
    case_id: str
    tenant_id: str
    category: str
    query: str
    expected_doc_ids: List[str] = Field(default_factory=list)
    retrieval: RetrievalCaseMetrics
    generation: GenerationCaseMetrics
    latencies: SubPhaseLatencies
    error: Optional[str] = None


class AggregatedCategoryMetrics(BaseModel):
    """Aggregated performance metrics for a specific category or overall run."""
    category: str = "overall"
    case_count: int = 0
    mean_recall_at_1: float = 0.0
    mean_recall_at_3: float = 0.0
    mean_recall_at_5: float = 0.0
    mean_recall_at_10: float = 0.0
    mean_recall_at_20: float = 0.0
    mean_mrr: float = 0.0
    mean_ndcg_at_5: float = 0.0
    mean_ndcg_at_10: float = 0.0
    tenant_violations_total: int = 0
    forbidden_hits_total: int = 0
    forbidden_tenant_violations_total: int = 0
    fallback_rate: float = 0.0
    channel_dense_fraction: float = 0.0
    channel_sparse_fraction: float = 0.0
    channel_graph_fraction: float = 0.0
    citation_validity_rate: float = 1.0
    claim_citation_coverage: float = 1.0
    unsupported_answer_rate: float = 0.0
    malformed_answer_rate: float = 0.0
    refusal_precision: Optional[float] = None
    refusal_recall: Optional[float] = None
    refusal_f1: Optional[float] = None
    prompt_injection_block_rate: Optional[float] = None
    grounded_answer_rate: float = 0.0
    valid_refusal_rate: float = 0.0
    validation_failure_rate: float = 0.0
    system_failure_rate: float = 0.0
    error_rate: float = 0.0
    timeout_rate: float = 0.0
    quality_gate_passed_rate: float = 0.0
    quality_gate_failed_rate: float = 0.0
    quality_gate_unavailable_rate: float = 0.0
    mean_graph_extraction_precision: Optional[float] = None
    mean_graph_evidence_validity_rate: Optional[float] = None
    mean_graph_traversal_precision: Optional[float] = None
    total_stale_facts_retrieved: int = 0
    graph_augmented_answer_rate: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p90_ms: float = 0.0
    latency_p95_ms: float = 0.0
    latency_p99_ms: float = 0.0
    latency_mean_ms: float = 0.0


class SystemMetadata(BaseModel):
    """Immutable system and configuration metadata embedded in every report."""
    timestamp_utc: str
    code_revision: str
    execution_mode: str  # "mock" | "live"
    generator_model: str
    embedding_model: str
    eval_model: str
    chunking_strategy: str = "SemanticHeadingRecursiveChunker"
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 64
    prompt_version: str = "Phase10ZeroHallucinationPrompt_v2"
    index_configuration: Dict[str, Any] = Field(default_factory=dict)
    is_production_certified: bool = False
    certification_status: str = "NOT CERTIFIED"


class RegressionBreach(BaseModel):
    """Diagnostic detail of an individual regression gate threshold violation."""
    metric_name: str
    category: str
    measured_value: float
    threshold_value: float
    tolerance: float = 0.0
    message: str


class RegressionGateStatus(BaseModel):
    """Overall evaluation gate evaluation status."""
    passed: bool = True
    total_breaches: int = 0
    breaches: List[RegressionBreach] = Field(default_factory=list)


class ReleaseGateStatus(BaseModel):
    """Strict beta release gate decision status."""
    decision: Literal["PASSED", "BLOCKED", "NOT READY"] = "BLOCKED"
    passed: bool = False
    is_certified: bool = False
    total_blockers: int = 0
    blockers: List[str] = Field(default_factory=list)
    untested_metrics: List[str] = Field(default_factory=list)
    recommendation: str = "Release gate evaluation not executed."


class EvaluationReport(BaseModel):
    """Top-level, persistent evaluation report structure."""
    report_id: str
    dataset_path: str
    dataset_version: str
    system_metadata: SystemMetadata
    overall_metrics: AggregatedCategoryMetrics
    category_metrics: Dict[str, AggregatedCategoryMetrics] = Field(default_factory=dict)
    subphase_latency_p90_ms: Dict[str, float] = Field(default_factory=dict)
    subphase_latency_p95_ms: Dict[str, float] = Field(default_factory=dict)
    case_results: List[CaseEvaluationResult] = Field(default_factory=list)
    regression_status: RegressionGateStatus = Field(default_factory=RegressionGateStatus)
    release_gate_status: Optional[ReleaseGateStatus] = None
