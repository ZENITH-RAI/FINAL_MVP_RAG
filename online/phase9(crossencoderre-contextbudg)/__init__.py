"""
Online Phase 3 (Phase 9): Cross-Encoder Reranking & Dynamic Context Token Budgeting.
"""

try:
    from .config import RerankerConfig
    from .context_assembler import ContextAssembler
    from .engine import RerankAndAssemblyEngine, get_default_engine, rerank_and_assemble
    from .reranker import CrossEncoderReranker
    from .schemas import ContextAssemblyBundle, RerankedChunk
except (ImportError, ValueError):
    try:
        from config import RerankerConfig
        from context_assembler import ContextAssembler
        from engine import RerankAndAssemblyEngine, get_default_engine, rerank_and_assemble
        from reranker import CrossEncoderReranker
        from schemas import ContextAssemblyBundle, RerankedChunk
    except (ImportError, AttributeError):
        import importlib.util
        from pathlib import Path
        _p9_dir = Path(__file__).resolve().parent
        def _load_p9(name):
            _p = _p9_dir / f"{name}.py"
            _sp = importlib.util.spec_from_file_location(f"_p9_{name}", str(_p))
            _m = importlib.util.module_from_spec(_sp)
            _sp.loader.exec_module(_m)
            return _m

        RerankerConfig = _load_p9("config").RerankerConfig
        ContextAssemblyBundle = _load_p9("schemas").ContextAssemblyBundle
        RerankedChunk = _load_p9("schemas").RerankedChunk
        CrossEncoderReranker = _load_p9("reranker").CrossEncoderReranker
        ContextAssembler = _load_p9("context_assembler").ContextAssembler
        _eng = _load_p9("engine")
        RerankAndAssemblyEngine = _eng.RerankAndAssemblyEngine
        get_default_engine = _eng.get_default_engine
        rerank_and_assemble = _eng.rerank_and_assemble

__all__ = [
    "RerankerConfig",
    "CrossEncoderReranker",
    "ContextAssembler",
    "RerankAndAssemblyEngine",
    "get_default_engine",
    "rerank_and_assemble",
    "ContextAssemblyBundle",
    "RerankedChunk",
]
