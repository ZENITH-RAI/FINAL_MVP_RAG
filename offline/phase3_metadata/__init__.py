"""
Phase 3: Metadata Addition Module for Production RAG System.

Exposes the primary public function:
    add_metadata(chunks: list[str], doc_metadata: Optional[dict] = None) -> list[dict]
"""

from .metadata import add_metadata

__all__ = ["add_metadata"]
