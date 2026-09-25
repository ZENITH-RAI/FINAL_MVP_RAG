"""
Configuration for Day 2.5: Semantic Extraction and Normalization.
"""

from dataclasses import dataclass
import os
from typing import Optional


# Dynamic binding to controller.phase_controls if available
try:
    from controller.phase_controls import Phase2_5Controls
    _p25 = Phase2_5Controls()
    _DEFAULT_MODEL = _p25.model_name
    _DEFAULT_TEMP = _p25.temperature
    _DEFAULT_RETRIES = _p25.max_retries
    _DEFAULT_BACKOFF = _p25.initial_backoff
except Exception:
    _DEFAULT_MODEL = "gemini-3-flash-preview"
    _DEFAULT_TEMP = 0.0
    _DEFAULT_RETRIES = 3
    _DEFAULT_BACKOFF = 2.0


@dataclass
class NormalizationConfig:
    """
    Tuning and runtime parameters for semantic normalization.
    Inherits live default values from controller.phase_controls.Phase2_5Controls.
    """
    model_name: str = os.getenv("GEMINI_MODEL", _DEFAULT_MODEL)
    temperature: float = _DEFAULT_TEMP
    max_retries: int = _DEFAULT_RETRIES
    retry_delay: float = _DEFAULT_BACKOFF
    timeout_seconds: float = 30.0
    fallback_on_error: bool = True
    clean_artifacts_first: bool = True
    max_workers: int = 2
    api_key: Optional[str] = None

