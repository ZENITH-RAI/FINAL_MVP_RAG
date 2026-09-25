"""
Day 4: Gemini Embedding Module for Modular RAG.
"""

from .config import EmbeddingConfig
from .client import get_gemini_client
from .embedder import embed_chunks, embed_query, embed_texts

__all__ = [
    "embed_chunks",
    "embed_query",
    "embed_texts",
    "EmbeddingConfig",
    "get_gemini_client",
]
