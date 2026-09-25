"""
Configuration management for Query Optimizer engine.
Loads environment variables and sets defaults for low-latency execution.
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
class QueryOptimizerConfig:
    """
    Configuration parameters for sub-300ms Query Understanding and Optimization.
    """
    model_name: str = field(default_factory=lambda: os.getenv("GEMINI_OPTIMIZER_MODEL", "gemini-3-flash-preview"))
    fallback_model_name: str = "gemini-flash-lite-latest"
    candidate_models: list = field(
        default_factory=lambda: [
            os.getenv("GEMINI_OPTIMIZER_MODEL", "gemini-3-flash-preview"),
            "gemini-3-flash-preview",
            "gemini-flash-lite-latest",
            "gemini-flash-latest",
        ]
    )
    temperature: float = 0.0
    timeout_seconds: float = 10.0
    max_retries: int = 1
    enable_fast_path: bool = True
    api_key: Optional[str] = field(default_factory=lambda: os.getenv("GEMINI_API_KEY"))

    def get_effective_api_key(self) -> Optional[str]:
        return self.api_key or os.getenv("GEMINI_API_KEY")
