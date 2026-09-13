"""
Configuration management for Grounded Generation and RAG Triad Evaluation.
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
class GenerationConfig:
    """
    Configuration parameters for Grounded Generation and Quality Gate Evaluation.
    """
    generator_model: str = "gemini-3.5-flash-lite"
    eval_model: str = "gemini-3.5-flash-lite"
    temperature: float = 0.0
    faithfulness_threshold: float = 0.90
    answer_relevance_threshold: float = 0.85
    # For focused questions against multi-chunk context blocks, 1-2 out of 5 chunks
    # being directly utilized represents healthy precision.
    context_relevance_threshold: float = 0.40
    enable_evaluation: bool = True
    api_key: Optional[str] = field(default_factory=lambda: os.getenv("GEMINI_API_KEY"))

    def get_effective_api_key(self) -> Optional[str]:
        return self.api_key or os.getenv("GEMINI_API_KEY")
