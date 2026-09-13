"""
Cross-Encoder Reranking and Context Assembly Engine.

Main pipeline orchestrator combining FlashRank cross-attention scoring
with greedy token budgeting and structured context formatting.
"""

import time
from typing import Any, List, Optional

try:
    from .config import RerankerConfig
    from .context_assembler import ContextAssembler
    from .reranker import CrossEncoderReranker
    from .schemas import ContextAssemblyBundle
except (ImportError, ValueError):
    try:
        from config import RerankerConfig
        from context_assembler import ContextAssembler
        from reranker import CrossEncoderReranker
        from schemas import ContextAssemblyBundle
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
        CrossEncoderReranker = _load_p9("reranker").CrossEncoderReranker
        ContextAssembler = _load_p9("context_assembler").ContextAssembler


class RerankAndAssemblyEngine:
    """
    Production Reranking and Context Assembly Engine.
    """

    def __init__(self, config: Optional[RerankerConfig] = None) -> None:
        self.config = config or RerankerConfig()
        self.reranker = CrossEncoderReranker(config=self.config)
        self.assembler = ContextAssembler()

    def process(
        self,
        query: str,
        candidates: List[Any],
        max_context_tokens: Optional[int] = None,
        top_n: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> ContextAssemblyBundle:
        """
        Executes end-to-end reranking and context assembly.
        """
        t0 = time.perf_counter()

        tokens_budget = max_context_tokens if max_context_tokens is not None else self.config.default_max_context_tokens
        limit_top_n = top_n if top_n is not None else self.config.default_top_n
        threshold = score_threshold if score_threshold is not None else self.config.default_score_threshold

        # 1. Cross-Encoder Reranking
        scored_candidates = self.reranker.rerank_candidates(query=query, candidates=candidates)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Token Budgeting & Citation Context Assembly
        expand_win = getattr(self.config, "enable_window_expansion", True)
        bundle = self.assembler.assemble(
            scored_candidates=scored_candidates,
            max_context_tokens=tokens_budget,
            top_n=limit_top_n,
            score_threshold=threshold,
            latency_ms=elapsed_ms,
            expand_window=expand_win,
        )

        return bundle


# Singleton default engine
_default_engine: Optional[RerankAndAssemblyEngine] = None


def get_default_engine() -> RerankAndAssemblyEngine:
    global _default_engine
    if _default_engine is None:
        _default_engine = RerankAndAssemblyEngine()
    return _default_engine


def rerank_and_assemble(
    query: str,
    candidates: List[Any],
    max_context_tokens: int = 2500,
    top_n: int = 5,
    score_threshold: float = 0.0001,
    expand_window: Optional[bool] = None,
    config: Optional[RerankerConfig] = None,
) -> ContextAssemblyBundle:
    """
    Public functional interface for Cross-Encoder Reranking & Context Assembly.

    Args:
        query: User search query or rewritten query string.
        candidates: List of candidate chunks (e.g. from Phase 8 Hybrid Retrieval).
        max_context_tokens: Maximum token budget allocated for context (default: 2500).
        top_n: Maximum number of reranked winning chunks to admit (default: 5).
        score_threshold: Minimum cross-encoder confidence cutoff (default: 0.0001).
        expand_window: Whether to expand chunk windows using adjacent parent context.
        config: Optional custom configuration overrides.

    Returns:
        ContextAssemblyBundle containing admitted chunks, formatted context block,
        token budget statistics, and sufficient context flag.
    """
    cfg = config or RerankerConfig()
    if expand_window is not None:
        cfg.enable_window_expansion = expand_window

    engine = RerankAndAssemblyEngine(config=cfg)
    return engine.process(
        query=query,
        candidates=candidates,
        max_context_tokens=max_context_tokens,
        top_n=top_n,
        score_threshold=score_threshold,
    )

