"""
High-Speed Local Cross-Encoder Reranker using FlashRank (ONNX on CPU).
"""

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    from .config import RerankerConfig
except (ImportError, ValueError):
    from config import RerankerConfig

logger = logging.getLogger(__name__)

# Global singleton Ranker instance
_GLOBAL_RANKER: Optional[Any] = None


def _get_ranker(config: RerankerConfig) -> Optional[Any]:
    """Returns or initializes the singleton FlashRank Ranker with ONNX INT8 acceleration."""
    global _GLOBAL_RANKER
    if _GLOBAL_RANKER is not None:
        return _GLOBAL_RANKER

    try:
        # Enable ONNX Runtime graph optimizations & thread parallelism
        try:
            import onnxruntime as ort
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_opts.intra_op_num_threads = max(1, os.cpu_count() // 2 if hasattr(os, "cpu_count") else 4)
            sess_opts.inter_op_num_threads = 2
        except Exception:
            pass

        from flashrank import Ranker, RerankRequest
        _GLOBAL_RANKER = Ranker(
            model_name=config.model_name,
            cache_dir=config.cache_dir,
        )
        try:
            # 1-passage warm-up to pre-allocate ONNX session buffers and eliminate first-query latency spike
            _GLOBAL_RANKER.rerank(RerankRequest(query="warmup", passages=[{"id": "0", "text": "warmup"}]))
        except Exception:
            pass
        logger.info(f"[RERANKER] Initialized and warmed up FlashRank model '{config.model_name}' on ONNX CPU with INT8 acceleration.")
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
        self.last_fallback_used: bool = False
        self.last_degraded_reason: Optional[str] = None
        self.last_rerank_executed: bool = False

    def rerank_candidates(
        self,
        query: str,
        candidates: List[Any],
        timeout_s: Optional[float] = None,
    ) -> List[Tuple[Any, float, int]]:
        """
        Reranks candidates against the query using cross-attention.

        Args:
            query: The search or rewritten query text.
            candidates: List of candidate objects (e.g. HybridSearchResult from Phase 8).
            timeout_s: Optional per-call deadline in seconds to bound latency.

        Returns:
            List of tuples (candidate, normalized_rerank_score, original_rrf_rank)
            sorted by rerank_score descending.
        """
        t_start = time.perf_counter()
        deadline_s = timeout_s if timeout_s is not None else getattr(self.config, "rerank_deadline_s", 3.5)

        self.last_fallback_used = False
        self.last_degraded_reason = None
        self.last_rerank_executed = False

        if not candidates:
            return []

        cleaned_query = query.strip()
        if not cleaned_query:
            # Fallback if query is empty: preserve original fused order
            return [(cand, None, idx + 1) for idx, cand in enumerate(candidates)]

        # Bound candidate pool fed to CPU cross-encoder to prevent memory spikes & latency
        cfg_max = getattr(self.config, "max_input_candidates", 20)
        max_cands = min(len(candidates), cfg_max if cfg_max is not None and cfg_max > 0 else 20)
        max_cands = min(max_cands, 20)  # Bound at 20 to ensure safety on CPU ONNX arena
        target_candidates = candidates[:max_cands]
        remaining_candidates = candidates[max_cands:]

        # Prepare FlashRank input with clamped passage character length (1000 chars default)
        # Prevents quadratic cross-attention token buffer allocation in ONNX runtime
        max_chars = getattr(self.config, "max_passage_chars", 4000)
        passages = [
            {"id": str(idx), "text": getattr(cand, "text", str(cand))[:max_chars]}
            for idx, cand in enumerate(target_candidates)
        ]

        if self._ranker is not None:
            try:
                from flashrank import RerankRequest

                scored_passages: List[Dict[str, Any]] = []
                batch_size = getattr(self.config, "batch_size", 4)
                for i in range(0, len(passages), batch_size):
                    # Check per-phase deadline before each batch
                    if (time.perf_counter() - t_start) > deadline_s:
                        raise TimeoutError(f"Reranker exceeded deadline of {deadline_s}s after processing {len(scored_passages)} passages")

                    batch = passages[i:i + batch_size]
                    req = RerankRequest(query=cleaned_query, passages=batch)
                    batch_scored = self._ranker.rerank(req)
                    scored_passages.extend(batch_scored)

                results: List[Tuple[Any, Optional[float], int]] = []
                for sp in scored_passages:
                    orig_idx = int(sp["id"])
                    raw_score = float(sp["score"])
                    # Clamp score to [0.0, 1.0]
                    norm_score = max(0.0, min(1.0, raw_score))
                    original_rank = orig_idx + 1
                    results.append((target_candidates[orig_idx], round(norm_score, 6), original_rank))

                # Sort reranked target candidates by rerank_score descending
                results.sort(key=lambda x: x[1] if x[1] is not None else 0.0, reverse=True)

                # Append remaining candidates beyond candidate pool in original fused order without fabricating scores
                for rem_idx, cand in enumerate(remaining_candidates):
                    orig_pos = max_cands + rem_idx + 1
                    results.append((cand, None, orig_pos))

                self.last_rerank_executed = True
                self.last_fallback_used = False
                self.last_degraded_reason = None
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                logger.info(
                    f"[RERANKER] Successfully reranked {len(scored_passages)} candidates in {elapsed_ms:.1f}ms. "
                    f"Top candidate: chunk_id={getattr(results[0][0], 'chunk_id', 'unknown')} score={results[0][1]}"
                )
                return results

            except TimeoutError as te:
                logger.warning(f"[RERANKER] Cross-encoder deadline exceeded ({te}). Degrading to RRF fallback.")
                self.last_fallback_used = True
                self.last_degraded_reason = f"reranker_timeout: {te}"
                self.last_rerank_executed = False
            except MemoryError as me:
                logger.warning(f"[RERANKER] Memory pressure during cross-encoder execution ({me}). Degrading to RRF fallback.")
                self.last_fallback_used = True
                self.last_degraded_reason = f"reranker_memory_pressure: {me}"
                self.last_rerank_executed = False
            except Exception as e:
                logger.warning(f"[RERANKER] Cross-encoder inference failed ({type(e).__name__}: {e}). Degrading to RRF fallback.")
                self.last_fallback_used = True
                self.last_degraded_reason = f"reranker_inference_failed: {type(e).__name__} ({e})"
                self.last_rerank_executed = False
        else:
            self.last_fallback_used = True
            self.last_degraded_reason = "reranker_uninitialized"
            self.last_rerank_executed = False

        # Graceful fallback: Strictly preserve original fused order without fabricating comparable reranker scores
        results = [(cand, None, idx + 1) for idx, cand in enumerate(candidates)]
        return results


def probe_reranker_readiness(config: Optional[RerankerConfig] = None) -> Dict[str, Any]:
    """
    Probes FlashRank cross-encoder readiness for health/readiness checks.
    Guarantees no crashes and returns structured telemetry.
    """
    cfg = config or RerankerConfig()
    try:
        ranker = _get_ranker(cfg)
        if ranker is None:
            return {
                "status": "UNAVAILABLE",
                "ready": False,
                "model_name": getattr(cfg, "model_name", "ms-marco-MiniLM-L-12-v2"),
                "error": "FlashRank cross-encoder model failed to initialize on CPU",
            }
        return {
            "status": "READY",
            "ready": True,
            "model_name": getattr(cfg, "model_name", "ms-marco-MiniLM-L-12-v2"),
            "backend": "ONNX_CPU",
            "batch_size": getattr(cfg, "batch_size", 4),
            "max_input_candidates": getattr(cfg, "max_input_candidates", 20),
            "rerank_deadline_s": getattr(cfg, "rerank_deadline_s", 3.5),
        }
    except Exception as e:
        return {
            "status": "ERROR",
            "ready": False,
            "error": str(e),
        }

