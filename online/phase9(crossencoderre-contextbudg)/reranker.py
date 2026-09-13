"""
High-Speed Local Cross-Encoder Reranker using FlashRank (ONNX on CPU).
"""

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    from .config import RerankerConfig
except (ImportError, ValueError):
    try:
        from config import RerankerConfig
    except (ImportError, AttributeError):
        import importlib.util
        from pathlib import Path
        _cfg_path = Path(__file__).resolve().parent / "config.py"
        _spec = importlib.util.spec_from_file_location("_p9_config", str(_cfg_path))
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        RerankerConfig = _mod.RerankerConfig

logger = logging.getLogger(__name__)

# Global singleton Ranker instance
_GLOBAL_RANKER: Optional[Any] = None


def _get_ranker(config: RerankerConfig) -> Optional[Any]:
    """Returns or initializes the singleton FlashRank Ranker."""
    global _GLOBAL_RANKER
    if _GLOBAL_RANKER is not None:
        return _GLOBAL_RANKER

    try:
        from flashrank import Ranker
        _GLOBAL_RANKER = Ranker(
            model_name=config.model_name,
            cache_dir=config.cache_dir,
        )
        logger.info(f"[RERANKER] Initialized FlashRank model '{config.model_name}' on CPU.")
    except Exception as e:
        logger.warning(f"[RERANKER] Failed to initialize FlashRank: {e}. Fallback will be active.")
        _GLOBAL_RANKER = None

    return _GLOBAL_RANKER


class CrossEncoderReranker:
    """
    Local Cross-Encoder Reranker executing token-to-token cross-attention between
    query and candidate passages on CPU via ONNX.
    """

    def __init__(self, config: Optional[RerankerConfig] = None) -> None:
        self.config = config or RerankerConfig()
        self._ranker = _get_ranker(self.config)

    def rerank_candidates(
        self,
        query: str,
        candidates: List[Any],
    ) -> List[Tuple[Any, float, int]]:
        """
        Reranks candidates against the query using cross-attention.

        Args:
            query: The search or rewritten query text.
            candidates: List of candidate objects (e.g. HybridSearchResult from Phase 8).

        Returns:
            List of tuples (candidate, normalized_rerank_score, original_rrf_rank)
            sorted by rerank_score descending.
        """
        if not candidates:
            return []

        cleaned_query = query.strip()
        if not cleaned_query:
            # Fallback if query is empty
            return [(cand, 0.0, idx + 1) for idx, cand in enumerate(candidates)]

        # Prepare FlashRank input
        # id: string index mapping back to candidates list
        passages = [
            {"id": str(idx), "text": getattr(cand, "text", str(cand))}
            for idx, cand in enumerate(candidates)
        ]

        if self._ranker is not None:
            try:
                from flashrank import RerankRequest

                req = RerankRequest(query=cleaned_query, passages=passages)
                scored_passages = self._ranker.rerank(req)

                results: List[Tuple[Any, float, int]] = []
                for sp in scored_passages:
                    orig_idx = int(sp["id"])
                    raw_score = float(sp["score"])
                    # Clamp score to [0.0, 1.0]
                    norm_score = max(0.0, min(1.0, raw_score))
                    original_rank = orig_idx + 1
                    results.append((candidates[orig_idx], round(norm_score, 6), original_rank))

                # Ensure sorted by rerank_score descending
                results.sort(key=lambda x: x[1], reverse=True)
                return results

            except Exception as e:
                logger.warning(f"[RERANKER] Cross-encoder inference failed: {e}. Degrading to RRF fallback.")

        # Graceful fallback: Use normalized RRF rank order
        results = []
        for idx, cand in enumerate(candidates):
            rrf_score = getattr(cand, "rrf_score", 1.0 / (60.0 + idx + 1))
            # Normalize approx to [0.0, 1.0]
            sim_score = getattr(cand, "dense_score", None)
            score = float(sim_score) if sim_score is not None else float(rrf_score * 30.0)
            norm_score = max(0.0, min(1.0, score))
            results.append((cand, round(norm_score, 6), idx + 1))

        results.sort(key=lambda x: x[1], reverse=True)
        return results
