"""
Configuration for Enterprise Hybrid Retrieval Engine.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Optional, Set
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


try:
    from core.config import get_config
    _p8_core_cfg = get_config()
except Exception:
    _p8_core_cfg = None


@dataclass
class RetrievalConfig:
    """
    Configuration parameters for Hybrid Retrieval (Dense + Sparse + Graph + RRF).
    Validated against empirical benchmarks to avoid arbitrary constants.
    """
    # PostgreSQL Connection Settings
    db_host: str = field(default_factory=lambda: (_p8_core_cfg.db.host if _p8_core_cfg else os.getenv("POSTGRES_HOST", "localhost")))
    db_port: int = field(default_factory=lambda: (_p8_core_cfg.db.port if _p8_core_cfg else int(os.getenv("POSTGRES_PORT", "5432"))))
    db_user: str = field(default_factory=lambda: (_p8_core_cfg.db.user if _p8_core_cfg else os.getenv("POSTGRES_USER", "postgres")))
    db_password: str = field(default_factory=lambda: (_p8_core_cfg.db.password if _p8_core_cfg else os.getenv("POSTGRES_PASSWORD", "")))
    db_name: str = field(default_factory=lambda: (_p8_core_cfg.db.database if _p8_core_cfg else os.getenv("POSTGRES_DB", "Ragstore")))

    # Gemini Embedding Settings
    gemini_api_key: Optional[str] = field(default_factory=lambda: (_p8_core_cfg.gemini.api_key if _p8_core_cfg else os.getenv("GEMINI_API_KEY")))
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL_NAME", "models/gemini-embedding-001"))
    embedding_dimension: int = field(default_factory=lambda: int(os.getenv("VECTOR_DIMENSION", "768")))
    task_type: str = "RETRIEVAL_QUERY"

    # Retrieval Pool & Overfetch Settings
    top_k: int = field(default_factory=lambda: int(os.getenv("RETRIEVAL_TOP_K", "20")))
    candidate_pool_size: int = field(default_factory=lambda: int(os.getenv("RETRIEVAL_CANDIDATE_POOL_SIZE", "50")))

    # pgvector HNSW Graph Search Tuning
    # ef_search defines the breadth of HNSW priority queue traversal
    # Must exceed candidate_pool_size to ensure high recall when filtering on tenant/metadata
    hnsw_ef_search: int = field(default_factory=lambda: int(os.getenv("HNSW_EF_SEARCH", "120")))
    hnsw_overfetch_factor: int = field(default_factory=lambda: int(os.getenv("HNSW_OVERFETCH_FACTOR", "2")))
    hnsw_iterative_scan: str = field(default_factory=lambda: os.getenv("HNSW_ITERATIVE_SCAN", "auto"))  # "auto", "relaxed", "strict", "off"

    # RRF Fusion & Channel Weights
    rrf_k: int = field(default_factory=lambda: int(os.getenv("RRF_K", "60")))
    dense_weight: float = field(default_factory=lambda: float(os.getenv("DENSE_CHANNEL_WEIGHT", "1.0")))
    sparse_weight: float = field(default_factory=lambda: float(os.getenv("SPARSE_CHANNEL_WEIGHT", "1.0")))
    graph_weight: float = field(default_factory=lambda: float(os.getenv("GRAPH_CHANNEL_WEIGHT", "1.0")))
    enable_adaptive_weights: bool = field(
        default_factory=lambda: os.getenv("ENABLE_ADAPTIVE_WEIGHTS", "true").lower() in ("1", "true", "yes")
    )

    # Lexical Full-Text Search Configuration
    # 'english' stems English words; 'simple' preserves exact Unicode tokens (Nepali, acronyms, IDs)
    fts_language: str = field(default_factory=lambda: os.getenv("FTS_LANGUAGE", "english"))

    # Metadata Filter Policy
    # 'relax_metadata_keep_tenant': If doc/page/section filters yield zero candidates, retry without optional filters while keeping tenant_id intact
    # 'strict_zero': Return 0 candidates if filter matches nothing
    filter_fallback_policy: str = field(default_factory=lambda: os.getenv("FILTER_FALLBACK_POLICY", "relax_metadata_keep_tenant"))
    min_expected_candidates: int = field(default_factory=lambda: int(os.getenv("MIN_EXPECTED_CANDIDATES", "2")))

    # Embedding Fallback Strategy
    # 'sparse_only': gracefully degrade to sparse lexical search without claiming hybrid
    # 'secondary_provider': configurable secondary embedding provider
    embedding_fallback_strategy: str = field(default_factory=lambda: os.getenv("EMBEDDING_FALLBACK_STRATEGY", "sparse_only"))

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """
        Validates retrieval configuration parameters to prevent invalid execution states.
        """
        if self.top_k <= 0:
            raise ValueError(f"top_k must be positive, got {self.top_k}")

        if self.candidate_pool_size < self.top_k:
            raise ValueError(
                f"candidate_pool_size ({self.candidate_pool_size}) cannot be less than top_k ({self.top_k})"
            )

        if self.hnsw_ef_search < self.candidate_pool_size:
            raise ValueError(
                f"hnsw_ef_search ({self.hnsw_ef_search}) must be at least candidate_pool_size ({self.candidate_pool_size})"
            )

        if self.rrf_k <= 0:
            raise ValueError(f"rrf_k must be positive, got {self.rrf_k}")

        if self.dense_weight <= 0 or self.sparse_weight <= 0 or self.graph_weight <= 0:
            raise ValueError("Channel weights (dense_weight, sparse_weight, graph_weight) must be positive")

        valid_languages: Set[str] = {"english", "simple", "auto"}
        if self.fts_language.lower() not in valid_languages:
            raise ValueError(
                f"Invalid fts_language '{self.fts_language}'. Allowed: {valid_languages}"
            )

        valid_policies: Set[str] = {"relax_metadata_keep_tenant", "strict_zero"}
        if self.filter_fallback_policy not in valid_policies:
            raise ValueError(
                f"Invalid filter_fallback_policy '{self.filter_fallback_policy}'. Allowed: {valid_policies}"
            )

    def get_connection_kwargs(self) -> dict:
        host = self.db_host
        if host in ("localhost", "::1", "127.0.0.1"):
            host = "127.0.0.1"
        return {
            "host": host,
            "port": self.db_port,
            "user": self.db_user,
            "password": self.db_password,
            "dbname": self.db_name,
            "sslmode": "disable" if host == "127.0.0.1" else os.getenv("POSTGRES_SSLMODE", "prefer"),
        }
