"""
Phase 4: Day 2.5 Semantic Extraction and Normalization Module.

Exposes the primary public function:
    normalize_chunks(chunks: list[str], config: Optional[NormalizationConfig] = None) -> list[str]

And configuration:
    NormalizationConfig
"""

from .config import NormalizationConfig
from .normalizer import normalize_chunks

__all__ = ["normalize_chunks", "NormalizationConfig"]
