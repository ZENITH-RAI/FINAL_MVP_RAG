"""
Configuration for Cross-Encoder Reranker and Context Budgeting.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Optional


@dataclass
class RerankerConfig:
    """
    Configuration parameters for local ONNX Cross-Encoder and Context Budgeting.
    """
    model_name: str = "ms-marco-MiniLM-L-12-v2"
    cache_dir: Optional[str] = field(
        default_factory=lambda: str(Path(__file__).resolve().parent / "model_cache")
    )
    default_score_threshold: float = 0.0001
    default_top_n: int = 5
    default_max_context_tokens: int = 2500
    enable_window_expansion: bool = True

