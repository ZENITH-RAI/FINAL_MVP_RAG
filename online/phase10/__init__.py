"""
Online Phase 4 (Phase 10): Grounded Generation & RAG Triad Evaluation.
"""

try:
    from .config import GenerationConfig
    from .evaluator import RAGTriadEvaluator
    from .generator import GroundedGenerator
    from .pipeline import RAGPipeline, RAGSession
    from .schemas import (
        CitationItem,
        PipelineTelemetry,
        RAGResponseBundle,
        RAGTriadScorecard,
    )
except (ImportError, ValueError):
    from config import GenerationConfig
    from evaluator import RAGTriadEvaluator
    from generator import GroundedGenerator
    from pipeline import RAGPipeline, RAGSession
    from schemas import (
        CitationItem,
        PipelineTelemetry,
        RAGResponseBundle,
        RAGTriadScorecard,
    )

__all__ = [
    "GenerationConfig",
    "GroundedGenerator",
    "RAGTriadEvaluator",
    "RAGSession",
    "RAGPipeline",
    "CitationItem",
    "RAGTriadScorecard",
    "PipelineTelemetry",
    "RAGResponseBundle",
]
