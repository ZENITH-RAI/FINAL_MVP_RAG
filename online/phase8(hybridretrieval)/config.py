"""
Configuration for Enterprise Hybrid Retrieval Engine.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Optional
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
class RetrievalConfig:
    """
    Configuration parameters for Hybrid Retrieval (Dense + Sparse + RRF).
    """
    # PostgreSQL Connection Settings
    db_host: str = field(default_factory=lambda: os.getenv("POSTGRES_HOST", "localhost"))
    db_port: int = field(default_factory=lambda: int(os.getenv("POSTGRES_PORT", "5432")))
    db_user: str = field(default_factory=lambda: os.getenv("POSTGRES_USER", "postgres"))
    db_password: str = field(default_factory=lambda: os.getenv("POSTGRES_PASSWORD", "postgres"))
    db_name: str = field(default_factory=lambda: os.getenv("POSTGRES_DB", "Ragstore"))

    # Gemini Embedding Settings
    gemini_api_key: Optional[str] = field(default_factory=lambda: os.getenv("GEMINI_API_KEY"))
    embedding_model: str = "models/gemini-embedding-001"
    embedding_dimension: int = 768
    task_type: str = "RETRIEVAL_QUERY"

    # Retrieval & RRF Fusion Settings
    top_k: int = 20
    rrf_k: int = 60
    candidate_pool_size: int = 50  # Overfetch per channel to give RRF sufficient overlap

    def get_connection_kwargs(self) -> dict:
        return {
            "host": self.db_host,
            "port": self.db_port,
            "user": self.db_user,
            "password": self.db_password,
            "dbname": self.db_name,
        }
