"""
Phase 2: Semantic Markdown Chunking Module.

Exposes the primary public function:
    chunk(markdown: str, config: Optional[ChunkingConfig] = None) -> list[str]

And configuration:
    ChunkingConfig
"""

from .chunker import chunk
from .config import ChunkingConfig

__all__ = ["chunk", "ChunkingConfig"]
