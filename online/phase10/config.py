"""
Configuration management for Grounded Generation and RAG Triad Evaluation.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import List, Optional
import dotenv


def load_project_env() -> None:
    """Discovers and loads .env from candidate project paths."""
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parents[1] / ".env",
        Path(__file__).resolve().parents[2] / ".env",
        Path(__file__).resolve().parents[2] / "offline" / ".env",
    ]
    for p in candidates:
        if p.exists():
            dotenv.load_dotenv(dotenv_path=p, override=False)
            break


load_project_env()


@dataclass
class GenerationConfig:
    """
    Configuration parameters for Grounded Generation and Quality Gate Evaluation.
    """
    generator_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_GENERATION_MODEL", "gemini-3-flash-preview")
    )
    eval_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_EVAL_MODEL", "gemini-3-flash-preview")
    )
    candidate_models: List[str] = field(
        default_factory=lambda: [
            os.getenv("GEMINI_GENERATION_MODEL", "gemini-3-flash-preview"),
            "gemini-3-flash-preview",
            "gemini-flash-latest",
            "gemini-flash-lite-latest",
        ]
    )
    temperature: float = 0.0
    faithfulness_threshold: float = 0.90
    answer_relevance_threshold: float = 0.85
    # For focused questions against multi-chunk context blocks, 1-2 out of 5 chunks
    # being directly utilized represents healthy precision.
    context_relevance_threshold: float = 0.40
    enable_evaluation: bool = True
    eval_mode: str = field(
        default_factory=lambda: os.getenv("RAG_EVAL_MODE", "llm_triad")
    )
    api_key: Optional[str] = field(default_factory=lambda: os.getenv("GEMINI_API_KEY"))
    max_retries: int = field(
        default_factory=lambda: int(os.getenv("RAG_MAX_RETRIES", "3"))
    )
    initial_retry_delay_s: float = field(
        default_factory=lambda: float(os.getenv("RAG_INITIAL_RETRY_DELAY_S", "0.5"))
    )
    max_retry_delay_s: float = field(
        default_factory=lambda: float(os.getenv("RAG_MAX_RETRY_DELAY_S", "2.0"))
    )

    def get_effective_api_key(self) -> Optional[str]:
        return self.api_key or os.getenv("GEMINI_API_KEY")


@dataclass
class RequestBudgetConfig:
    """
    End-to-end request limits, timeouts, concurrency bounds, and retry budgets.
    """
    max_query_length: int = field(
        default_factory=lambda: int(os.getenv("RAG_MAX_QUERY_LENGTH", "2000"))
    )
    max_context_tokens: int = field(
        default_factory=lambda: int(os.getenv("RAG_MAX_CONTEXT_TOKENS", "4000"))
    )
    max_output_tokens: int = field(
        default_factory=lambda: int(os.getenv("RAG_MAX_OUTPUT_TOKENS", "1024"))
    )
    total_request_timeout_s: float = field(
        default_factory=lambda: float(os.getenv("RAG_TOTAL_REQUEST_TIMEOUT_S", "30.0"))
    )
    optimizer_timeout_s: float = field(
        default_factory=lambda: float(os.getenv("RAG_OPTIMIZER_TIMEOUT_S", "5.0"))
    )
    retrieval_timeout_s: float = field(
        default_factory=lambda: float(os.getenv("RAG_RETRIEVAL_TIMEOUT_S", "5.0"))
    )
    graph_timeout_s: float = field(
        default_factory=lambda: float(os.getenv("RAG_GRAPH_TIMEOUT_S", "3.0"))
    )
    rerank_timeout_s: float = field(
        default_factory=lambda: float(os.getenv("RAG_RERANK_TIMEOUT_S", "4.0"))
    )
    generation_timeout_s: float = field(
        default_factory=lambda: float(os.getenv("RAG_GENERATION_TIMEOUT_S", "20.0"))
    )
    eval_timeout_s: float = field(
        default_factory=lambda: float(os.getenv("RAG_EVAL_TIMEOUT_S", "5.0"))
    )
    max_stream_duration_s: float = field(
        default_factory=lambda: float(os.getenv("RAG_MAX_STREAM_DURATION_S", "30.0"))
    )
    stream_queue_maxsize: int = field(
        default_factory=lambda: int(os.getenv("RAG_STREAM_QUEUE_MAXSIZE", "30"))
    )
    max_concurrent_requests: int = field(
        default_factory=lambda: int(os.getenv("RAG_MAX_CONCURRENT_REQUESTS", "20"))
    )
    max_queued_requests: int = field(
        default_factory=lambda: int(os.getenv("RAG_MAX_QUEUED_REQUESTS", "50"))
    )
    per_tenant_max_concurrent: int = field(
        default_factory=lambda: int(os.getenv("RAG_PER_TENANT_MAX_CONCURRENT", "3"))
    )
    per_tenant_rate_limit_rps: float = field(
        default_factory=lambda: float(os.getenv("RAG_PER_TENANT_RATE_LIMIT_RPS", "5.0"))
    )
    per_tenant_burst_capacity: int = field(
        default_factory=lambda: int(os.getenv("RAG_PER_TENANT_BURST_CAPACITY", "10"))
    )
    max_retries: int = field(
        default_factory=lambda: int(os.getenv("RAG_MAX_RETRIES", "3"))
    )
    initial_retry_delay_s: float = field(
        default_factory=lambda: float(os.getenv("RAG_INITIAL_RETRY_DELAY_S", "0.5"))
    )
    max_retry_delay_s: float = field(
        default_factory=lambda: float(os.getenv("RAG_MAX_RETRY_DELAY_S", "2.0"))
    )

