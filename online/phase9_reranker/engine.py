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
    from config import RerankerConfig
    from context_assembler import ContextAssembler
    from reranker import CrossEncoderReranker
    from schemas import ContextAssemblyBundle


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
        graph_triples: Optional[List[dict]] = None,
        tenant_id: Optional[str] = None,
        fallback_score_threshold: Optional[float] = None,
        allow_deliberate_fallback: Optional[bool] = None,
    ) -> ContextAssemblyBundle:
        """
        Executes end-to-end reranking and context assembly.
        """
        t0 = time.perf_counter()

        tokens_budget = max_context_tokens if max_context_tokens is not None else self.config.default_max_context_tokens
        limit_top_n = top_n if top_n is not None else self.config.default_top_n
        threshold = score_threshold if score_threshold is not None else self.config.default_score_threshold
        fallback_thresh = (
            fallback_score_threshold
            if fallback_score_threshold is not None
            else getattr(self.config, "fallback_score_threshold", 0.08)
        )
        allow_fb = (
            allow_deliberate_fallback
            if allow_deliberate_fallback is not None
            else getattr(self.config, "allow_deliberate_fallback", True)
        )

        # 1. Cross-Encoder Reranking with safe exception fallback
        try:
            scored_candidates = self.reranker.rerank_candidates(query=query, candidates=candidates)
        except Exception as e:
            # Preserve original fused order without fabricating artificial reranker scores
            scored_candidates = [(cand, None, idx + 1) for idx, cand in enumerate(candidates)]
            self.reranker.last_fallback_used = True
            self.reranker.last_degraded_reason = f"reranker_exception: {e}"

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
            graph_triples=graph_triples,
            tenant_id=tenant_id,
            fallback_score_threshold=fallback_thresh,
            allow_deliberate_fallback=allow_fb,
        )

        if getattr(self.reranker, "last_fallback_used", False):
            bundle.is_degraded_state = True
            bundle.fallback_admitted = True
            bundle.rejection_reason = getattr(self.reranker, "last_degraded_reason", "reranker_fallback_active")

        return bundle

    # Alias for caller compatibility
    rerank_and_assemble = process


# Singleton default engine
_default_engine: Optional[RerankAndAssemblyEngine] = None
_last_engine: Optional[RerankAndAssemblyEngine] = None


class _RerankerModuleProxy:
    """Provides module-level access to the most recent reranker telemetry."""
    @property
    def last_fallback_used(self) -> bool:
        eng = _last_engine or _default_engine
        return getattr(getattr(eng, "reranker", None), "last_fallback_used", False)

    @property
    def last_degraded_reason(self) -> Optional[str]:
        eng = _last_engine or _default_engine
        return getattr(getattr(eng, "reranker", None), "last_degraded_reason", None)

    @property
    def last_rerank_executed(self) -> bool:
        eng = _last_engine or _default_engine
        return getattr(getattr(eng, "reranker", None), "last_rerank_executed", False)


reranker = _RerankerModuleProxy()


def get_default_engine() -> RerankAndAssemblyEngine:
    global _default_engine
    if _default_engine is None:
        _default_engine = RerankAndAssemblyEngine()
    return _default_engine


def rerank_and_assemble(
    query: str,
    candidates: List[Any],
    max_context_tokens: int = 2500,
    top_n: int = 7,
    score_threshold: Optional[float] = None,
    expand_window: Optional[bool] = None,
    graph_triples: Optional[List[dict]] = None,
    config: Optional[RerankerConfig] = None,
    tenant_id: Optional[str] = None,
    fallback_score_threshold: Optional[float] = None,
    allow_deliberate_fallback: Optional[bool] = None,
) -> ContextAssemblyBundle:
    """
    Public functional interface for Cross-Encoder Reranking & Context Assembly.
    """
    global _last_engine
    cfg = config or RerankerConfig()
    if expand_window is not None:
        cfg.enable_window_expansion = expand_window

    engine = RerankAndAssemblyEngine(config=cfg)
    _last_engine = engine
    return engine.process(
        query=query,
        candidates=candidates,
        max_context_tokens=max_context_tokens,
        top_n=top_n,
        score_threshold=score_threshold,
        graph_triples=graph_triples,
        tenant_id=tenant_id,
        fallback_score_threshold=fallback_score_threshold,
        allow_deliberate_fallback=allow_deliberate_fallback,
    )

