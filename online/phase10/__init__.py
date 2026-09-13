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
    try:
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
    except (ImportError, AttributeError):
        import importlib.util
        from pathlib import Path
        _p10_dir = Path(__file__).resolve().parent
        def _load_p10(name):
            _p = _p10_dir / f"{name}.py"
            _sp = importlib.util.spec_from_file_location(f"_p10_{name}", str(_p))
            _m = importlib.util.module_from_spec(_sp)
            _sp.loader.exec_module(_m)
            return _m

        GenerationConfig = _load_p10("config").GenerationConfig
        RAGTriadEvaluator = _load_p10("evaluator").RAGTriadEvaluator
        GroundedGenerator = _load_p10("generator").GroundedGenerator
        _pipe = _load_p10("pipeline")
        RAGPipeline = _pipe.RAGPipeline
        RAGSession = _pipe.RAGSession
        _sch = _load_p10("schemas")
        CitationItem = _sch.CitationItem
        PipelineTelemetry = _sch.PipelineTelemetry
        RAGResponseBundle = _sch.RAGResponseBundle
        RAGTriadScorecard = _sch.RAGTriadScorecard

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
