"""
Database and Storage Configuration for Day 5 PostgreSQL + pgvector Module.
"""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


# Dynamic binding to controller.phase_controls if available
try:
    from controller.phase_controls import Phase5Controls
    _p5 = Phase5Controls()
    _DEFAULT_DB = _p5.database_name
    _DEFAULT_DIM = _p5.vector_dimension
except Exception:
    _DEFAULT_DB = "Ragstore"
    _DEFAULT_DIM = 768


@dataclass
class DatabaseConfig:
    """Connection and vector configuration for PostgreSQL / pgvector."""
    host: str = "localhost"
    port: int = 5432
    user: str = "postgres"
    password: str = "zenith123"
    database: str = _DEFAULT_DB
    vector_dimension: int = _DEFAULT_DIM
    min_pool_size: int = 1
    max_pool_size: int = 10

    @classmethod
    def from_env(cls) -> "DatabaseConfig":
        workspace_dir = Path(__file__).resolve().parent.parent
        env_file = workspace_dir / ".env"
        if env_file.exists():
            load_dotenv(dotenv_path=env_file)
        else:
            load_dotenv()

        return cls(
            host=os.environ.get("POSTGRES_HOST", "localhost"),
            port=int(os.environ.get("POSTGRES_PORT", 5432)),
            user=os.environ.get("POSTGRES_USER", "postgres"),
            password=os.environ.get("POSTGRES_PASSWORD", "zenith123"),
            database=os.environ.get("POSTGRES_DB", "Ragstore"),
            vector_dimension=int(os.environ.get("VECTOR_DIMENSION", 768)),
        )

    def get_connection_string(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"
