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


try:
    from core.config import get_config
    _p6_core_cfg = get_config()
except Exception:
    _p6_core_cfg = None


@dataclass
class DatabaseConfig:
    """Connection and vector configuration for PostgreSQL / pgvector."""
    host: str = _p6_core_cfg.db.host if _p6_core_cfg else "localhost"
    port: int = _p6_core_cfg.db.port if _p6_core_cfg else 5432
    user: str = _p6_core_cfg.db.user if _p6_core_cfg else "postgres"
    password: str = _p6_core_cfg.db.password if _p6_core_cfg else ""
    database: str = _p6_core_cfg.db.database if _p6_core_cfg else _DEFAULT_DB
    vector_dimension: int = _DEFAULT_DIM
    min_pool_size: int = 1
    max_pool_size: int = 10

    @classmethod
    def from_env(cls) -> "DatabaseConfig":
        try:
            from core.config import get_config
            cfg = get_config().db
            return cls(
                host=cfg.host,
                port=cfg.port,
                user=cfg.user,
                password=cfg.password,
                database=cfg.database,
                vector_dimension=_DEFAULT_DIM,
            )
        except Exception:
            return cls(
                host=os.environ.get("POSTGRES_HOST", "localhost"),
                port=int(os.environ.get("POSTGRES_PORT", 5432)),
                user=os.environ.get("POSTGRES_USER", "postgres"),
                password=os.environ.get("POSTGRES_PASSWORD", ""),
                database=os.environ.get("POSTGRES_DB", "Ragstore"),
                vector_dimension=int(os.environ.get("VECTOR_DIMENSION", 768)),
            )

    def get_connection_string(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"
