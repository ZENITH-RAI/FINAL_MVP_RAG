"""
Configuration parameters for Phase 6.9 PostgreSQL Semantic Caching Layer.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

try:
    from core.config import get_config
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from core.config import get_config


@dataclass
class SemanticCacheConfig:
    """Settings controlling the PostgreSQL two-tier semantic query cache."""
    enabled: bool = field(
        default_factory=lambda: os.getenv("SEMANTIC_CACHE_ENABLED", os.getenv("CACHE_ENABLED", "true")).lower() in ("true", "1", "yes")
    )
    similarity_threshold: float = 0.95           # Cosine similarity floor (>= 0.95)
    ttl_seconds: int = 86400                     # 24 hours default expiration
    cache_refusals: bool = False                 # Never cache refusals
    embedding_model: str = "models/gemini-embedding-001"
    embedding_dimension: int = 768
    task_type: str = "RETRIEVAL_QUERY"
    
    # PostgreSQL Connection Parameters
    db_host: str = field(default_factory=lambda: get_config().db.host)
    db_port: int = field(default_factory=lambda: get_config().db.port)
    db_user: str = field(default_factory=lambda: get_config().db.user)
    db_password: str = field(default_factory=lambda: get_config().db.password)
    db_name: str = field(default_factory=lambda: get_config().db.database)
    gemini_api_key: str = field(default_factory=lambda: (get_config().gemini.api_key or ""))

    @classmethod
    def from_env(cls) -> "SemanticCacheConfig":
        cfg = get_config()
        return cls(
            db_host=cfg.db.host,
            db_port=cfg.db.port,
            db_user=cfg.db.user,
            db_password=cfg.db.password,
            db_name=cfg.db.database,
            gemini_api_key=cfg.gemini.api_key or "",
        )
