"""
Online Phase 1 (Phase 7): Query Understanding, Rewriting & Filter Extraction.

Provides sub-300ms query optimization, coreference resolution, intent classification,
query decomposition, metadata filter extraction, and zero-crash fallback.
"""

try:
    from .config import QueryOptimizerConfig
    from .optimizer import QueryOptimizer, get_default_optimizer, optimize_query
    from .schemas import (
        IntentType,
        MetadataFilters,
        OptimizedQueryBundle,
        RawOptimizerOutput,
    )
except ImportError:
    from config import QueryOptimizerConfig
    from optimizer import QueryOptimizer, get_default_optimizer, optimize_query
    from schemas import (
        IntentType,
        MetadataFilters,
        OptimizedQueryBundle,
        RawOptimizerOutput,
    )

__all__ = [
    "QueryOptimizerConfig",
    "QueryOptimizer",
    "get_default_optimizer",
    "optimize_query",
    "IntentType",
    "MetadataFilters",
    "OptimizedQueryBundle",
    "RawOptimizerOutput",
]
