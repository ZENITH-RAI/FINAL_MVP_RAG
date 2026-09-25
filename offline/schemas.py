"""
Strongly typed data contracts for offline document ingestion quality, provenance, and resilience.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


PhaseStatus = Literal["SUCCESS", "SKIPPED", "FAILED", "ROLLED_BACK"]
IngestionStatus = Literal["SUCCESS", "PARTIAL", "FAILED", "ROLLED_BACK"]


class PDFValidationMetrics(BaseModel):
    """Extraction and layout metrics measured during PDF intake and conversion."""
    page_count: int = 0
    pages_with_text: int = 0
    pages_requiring_ocr: int = 0
    ocr_failures: int = 0
    image_count: int = 0
    table_count: int = 0
    table_extraction_failures: int = 0
    extracted_characters: int = 0
    extracted_tokens: int = 0


class ChunkDistributionMetrics(BaseModel):
    """Statistical token distribution and provenance completeness for generated chunks."""
    total_chunks: int = 0
    min_tokens: int = 0
    max_tokens: int = 0
    mean_tokens: float = 0.0
    p50_tokens: float = 0.0
    p95_tokens: float = 0.0
    chunks_exceeding_limit: int = 0
    chunks_with_missing_provenance: int = 0
    duplicate_chunk_ids_count: int = 0


class EmbeddingExecutionMetrics(BaseModel):
    """Performance, consistency, and retry accounting for dense vector embedding."""
    requested_count: int = 0
    successful_count: int = 0
    failed_count: int = 0
    retried_count: int = 0
    skipped_count: int = 0
    embedding_dimension: int = 768
    dimension_consistent: bool = True


class StorageExecutionMetrics(BaseModel):
    """Database insertion, update, and atomic rollback accounting."""
    rows_inserted: int = 0
    rows_updated: int = 0
    rows_rejected: int = 0
    rows_rolled_back: int = 0
    verify_retrievable_count: int = 0


class GraphExecutionMetrics(BaseModel):
    """Entity and relationship extraction metrics for GraphRAG knowledge store."""
    nodes_inserted: int = 0
    edges_inserted: int = 0
    facts_inserted: int = 0
    rejected_count: int = 0


class PhaseExecutionStats(BaseModel):
    """Execution telemetry recorded for each discrete offline sub-phase."""
    phase_name: str
    duration_ms: float = 0.0
    input_count: int = 0
    output_count: int = 0
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    retries: int = 0
    status: PhaseStatus = "SUCCESS"
    details: Dict[str, Any] = Field(default_factory=dict)


class IntegrityCheckResult(BaseModel):
    """Deterministic pre-release integrity check evaluation result."""
    check_name: str
    passed: bool
    message: str


class IngestionRunRecord(BaseModel):
    """
    Immutable, structured record of a complete document ingestion run.
    Contains full provenance, granular phase metrics, integrity checks, and final release state.
    """
    ingestion_run_id: str = Field(..., description="Unique run identifier e.g. 'run_abc123'")
    tenant_id: str = Field(..., description="Target tenant isolation partition")
    doc_id: str = Field(..., description="Canonical document ID")
    version_id: str = Field(..., description="Stable content version ID e.g. 'v_hash_run'")
    original_filename: str = Field(..., description="Original name of uploaded document")
    source_hash: str = Field(..., description="SHA-256 hex digest of source file")
    file_size_bytes: int = Field(default=0, description="Size of source file in bytes")
    mime_type: str = Field(default="application/pdf", description="MIME type of source document")
    pipeline_version: str = Field(default="2.0.0", description="Offline pipeline engine version")
    git_revision: str = Field(default="git-revision-unavailable", description="Git commit hash")
    start_time: str = Field(..., description="ISO 8601 UTC timestamp of execution start")
    end_time: str = Field(..., description="ISO 8601 UTC timestamp of execution finish")
    total_duration_ms: float = Field(default=0.0, description="End-to-end elapsed execution time in ms")
    status: IngestionStatus = Field(default="SUCCESS", description="Final release state")
    failure_reason: Optional[str] = Field(default=None, description="Detailed reason for failure if applicable")
    failed_phase: Optional[str] = Field(default=None, description="Name of the sub-phase where failure occurred")
    rollback_performed: bool = Field(default=False, description="True if atomic rollback/cleanup was executed")
    idempotent_skip: bool = Field(default=False, description="True if run was skipped because version already active")

    # Detailed sub-phase metric models
    pdf_metrics: Optional[PDFValidationMetrics] = None
    chunk_metrics: Optional[ChunkDistributionMetrics] = None
    embedding_metrics: Optional[EmbeddingExecutionMetrics] = None
    storage_metrics: Optional[StorageExecutionMetrics] = None
    graph_metrics: Optional[GraphExecutionMetrics] = None

    # Step-by-step phase tracking
    phases: Dict[str, PhaseExecutionStats] = Field(default_factory=dict)
    integrity_checks: List[IntegrityCheckResult] = Field(default_factory=list)
    artifact_locations: Dict[str, str] = Field(default_factory=dict)
    database_verification: Dict[str, Any] = Field(default_factory=dict)
