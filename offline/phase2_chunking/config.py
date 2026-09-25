"""
Configuration for Phase 2: Semantic Markdown Chunking.
"""

from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class ChunkingConfig:
    """
    Tuning parameters for semantic markdown chunking.

    Attributes:
        max_chunk_tokens: Maximum target token count per chunk.
                          Default 600 (optimal for standard embedding models).
        min_chunk_tokens: Minimum desired token count for standalone chunks.
                          Prevents microscopic fragments; smaller units are merged.
        overlap_tokens: Number of tokens to overlap when an oversized block/paragraph
                        must be split across boundaries.
        include_heading_context: Whether to prepend parent heading hierarchy breadcrumbs
                                 to every chunk (e.g. # Title\\n\\n## Section).
        max_heading_depth: Maximum heading depth to include in breadcrumbs (default 4).
        token_counter: Optional custom callable(str) -> int. If None, uses the
                       built-in zero-dependency BPE-approximating token estimator.
    """

    max_chunk_tokens: int = 600
    min_chunk_tokens: int = 40
    overlap_tokens: int = 80
    table_headroom_tokens: int = 400
    include_heading_context: bool = True
    max_heading_depth: int = 4
    token_counter: Optional[Callable[[str], int]] = None
