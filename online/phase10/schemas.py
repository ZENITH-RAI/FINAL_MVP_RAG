"""
Strongly typed data contracts for Grounded Generation and RAG Triad Evaluation.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class CitationItem(BaseModel):
    """
    Extracted citation provenance for an individual factual assertion.
    """
    doc_id: str = Field(..., description="Document identifier cited, e.g. 'attention_is_all_you_need'")
    page: Optional[int] = Field(default=None, description="Page number within source document")
    section: Optional[str] = Field(default=None, description="Section heading cited")
    quoted_snippet: str = Field(default="", description="Relevant sentence or snippet from source context")


class RAGTriadScorecard(BaseModel):
    """
    Programmatic scorecard assessing the 3 core dimensions of RAG quality.
    """
    faithfulness_score: float = Field(
        ...,
        description="Ratio of factual claims in answer supported by context [0.0 - 1.0]. Threshold: >= 0.90"
    )
    answer_relevance_score: float = Field(
        ...,
        description="Directness with which the answer addresses the user question [0.0 - 1.0]. Threshold: >= 0.85"
    )
    context_relevance_score: float = Field(
        ...,
        description="Proportion of admitted context chunks actually useful in answer [0.0 - 1.0]. Threshold: >= 0.70"
    )
    passed_quality_gate: bool = Field(
        ...,
        description="True if all three scores meet or exceed their respective compliance thresholds"
    )
    reasoning: Optional[str] = Field(
        default=None,
        description="Diagnostic explanation of the evaluation scores"
    )


class PipelineTelemetry(BaseModel):
    """
    Latency breakdown and telemetry across all four online phases.
    """
    optimizer_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    eval_latency_ms: float = 0.0
    total_latency_ms: float = 0.0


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
    evaluation: RAGTriadScorecard = Field(
        ...,
        description="Automated RAG Triad evaluation metrics"
    )
    telemetry: PipelineTelemetry = Field(
        default_factory=PipelineTelemetry,
        description="Execution latency metrics across all online pipeline phases"
    )
