"""
Configuration for Day 4: Gemini Embedding Module.
"""

from dataclasses import dataclass
import os
from typing import Optional


# Dynamic binding to controller.phase_controls if available
try:
    from controller.phase_controls import Phase4Controls
    _p4 = Phase4Controls()
    _DEFAULT_MODEL = _p4.embedding_model
    _DEFAULT_DIM = _p4.embedding_dimension
    _DEFAULT_BATCH = _p4.batch_size
    _DEFAULT_RETRIES = _p4.max_retries
    _DEFAULT_NORM = _p4.normalize_vectors
    _DEFAULT_DELAY = _p4.rate_limit_delay
except Exception:
    _DEFAULT_MODEL = "gemini-embedding-001"
    _DEFAULT_DIM = 768
    _DEFAULT_BATCH = 20
    _DEFAULT_RETRIES = 5
    _DEFAULT_NORM = False
    _DEFAULT_DELAY = 0.5


@dataclass
class EmbeddingConfig:
    """
    Configuration parameters for Gemini embedding generation.
    Inherits live default values from controller.phase_controls.Phase4Controls.
    """
    model_name: str = _DEFAULT_MODEL
    task_type: str = "RETRIEVAL_DOCUMENT"
    output_dimensionality: Optional[int] = _DEFAULT_DIM
    batch_size: int = _DEFAULT_BATCH
    max_retries: int = max(8, _DEFAULT_RETRIES)
    initial_backoff: float = 2.0
    max_backoff: float = 75.0
    normalize: bool = _DEFAULT_NORM
    rate_limit_delay: float = max(0.6, _DEFAULT_DELAY)
    api_key: Optional[str] = None

