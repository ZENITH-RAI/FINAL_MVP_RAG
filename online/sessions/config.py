"""
Configuration parameters for Multi-Turn Session Storage and Lifecycle Management.
"""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

_ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if (_ROOT_DIR / "offline" / ".env").exists():
    load_dotenv(_ROOT_DIR / "offline" / ".env")
if (_ROOT_DIR / ".env").exists():
    load_dotenv(_ROOT_DIR / ".env")


@dataclass
class SessionConfig:
    """Bounded, safe conversation session configuration."""
    storage_backend: str = os.getenv("RAG_SESSION_STORAGE_BACKEND", "postgres").strip().lower()
    default_ttl_seconds: float = float(os.getenv("RAG_SESSION_DEFAULT_TTL_S", "3600.0"))
    max_turns: int = int(os.getenv("RAG_SESSION_MAX_TURNS", "10"))
    max_stored_tokens: int = int(os.getenv("RAG_SESSION_MAX_STORED_TOKENS", "4000"))
    max_sessions_per_tenant: int = int(os.getenv("RAG_SESSION_MAX_PER_TENANT", "1000"))
    max_global_sessions: int = int(os.getenv("RAG_SESSION_MAX_GLOBAL", "50000"))
    prune_strategy: str = os.getenv("RAG_SESSION_PRUNE_STRATEGY", "summarize_constraints").strip()

    # PostgreSQL Connection parameters
    db_host: str = os.getenv("POSTGRES_HOST", "localhost")
    db_port: int = int(os.getenv("POSTGRES_PORT", "5432"))
    db_user: str = os.getenv("POSTGRES_USER", "postgres")
    db_password: str = os.getenv("POSTGRES_PASSWORD", "postgres")
    db_name: str = os.getenv("POSTGRES_DB", "rag_db")

    @classmethod
    def from_env(cls) -> "SessionConfig":
        return cls()
