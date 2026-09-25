"""
Phase Knowledge Graph (GraphRAG): Entity-Relationship Extraction & PostgreSQL Graph Store.
"""

from .config import KGExtractionConfig
from .extractor import (
    extract_graph_from_chunk,
    extract_graph_from_chunks,
)
from .schemas import (
    ChunkGraphExtraction,
    DocumentGraphBundle,
    EntityNode,
    RelationshipEdge,
)
from .store import GraphStore, init_graph_db

__all__ = [
    "KGExtractionConfig",
    "extract_graph_from_chunk",
    "extract_graph_from_chunks",
    "ChunkGraphExtraction",
    "DocumentGraphBundle",
    "EntityNode",
    "RelationshipEdge",
    "GraphStore",
    "init_graph_db",
]
