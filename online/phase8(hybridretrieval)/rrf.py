"""
Reciprocal Rank Fusion (RRF) and Multi-Subquery Aggregation.

Implements mathematically principled fusion:
RRF_Score(d) = sum_{m in {dense, sparse}} (1 / (k + rank_m(d)))
with k = 60.
"""

from typing import Any, Dict, List, Optional, Tuple

try:
    from .schemas import HybridSearchResult
except (ImportError, ValueError):
    try:
        from schemas import HybridSearchResult
    except (ImportError, AttributeError):
        import importlib.util
        from pathlib import Path
        _sch_path = Path(__file__).resolve().parent / "schemas.py"
        _spec = importlib.util.spec_from_file_location("_p8_schemas", str(_sch_path))
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        HybridSearchResult = _mod.HybridSearchResult


import re

def compute_adaptive_weights(query: str) -> Tuple[float, float]:
    """
    Dynamically computes (dense_weight, sparse_weight) based on query characteristics.

    Rules:
      - Exact queries (quotes, section/article anchors, numbers/currencies, identifiers):
        Boost sparse (lexical) weight (1.3 - 1.6) and scale dense down (0.7 - 0.9).
      - Conceptual/exploratory queries (how, why, explain, summarize, compare):
        Boost dense (vector) weight (1.6) and scale sparse down (0.7).
      - Balanced queries: (1.0, 1.0).

    Returns:
        Tuple of (dense_weight, sparse_weight).
    """
    if not query or not query.strip():
        return 1.0, 1.0

    q_lower = query.lower()

    # 1. Exact Lexical Signals
    has_quotes = bool(re.search(r'["\'][^"\']+["\']', query))
    has_anchors = bool(re.search(r'\b(article|annex|section|recital|table|figure|chapter|clause|paragraph|para)\b', q_lower))
    has_numbers_or_currencies = bool(re.search(r'(\d+|€|\$|eur|usd|%|percent|fine|penalty)', q_lower))
    has_acronyms = bool(re.search(r'\b[A-Z]{2,}\b', query))
    has_identifiers = bool(re.search(r'\b[a-zA-Z0-9]+[-_][a-zA-Z0-9_-]+\b', query))

    lexical_score = 0
    if has_quotes:
        lexical_score += 2
    if has_anchors:
        lexical_score += 2
    if has_identifiers:
        lexical_score += 2
    if has_numbers_or_currencies:
        lexical_score += 1
    if has_acronyms:
        lexical_score += 1

    # 2. Dense / Semantic Signals
    has_explanatory = bool(re.search(r'\b(how|why|explain|describe|summarize|overview|relationship|difference|compare)\b', q_lower))
    semantic_score = 0
    if has_explanatory:
        semantic_score += 2

    if lexical_score >= 2 and semantic_score == 0:
        return 0.7, 1.6
    elif lexical_score >= 2 and semantic_score > 0:
        return 0.9, 1.3
    elif semantic_score >= 2 and lexical_score == 0:
        return 1.6, 0.7
    else:
        return 1.0, 1.0


def reciprocal_rank_fusion(
    dense_results: List[Dict[str, Any]],
    sparse_results: List[Dict[str, Any]],
    top_k: int = 20,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
) -> List[HybridSearchResult]:
    """
    Fuses ranked candidate lists from Dense and Sparse channels using Weighted Reciprocal Rank Fusion.

    Formula:
        RRF_Score(d) = (dense_weight / (rrf_k + dense_rank)) + (sparse_weight / (rrf_k + sparse_rank))

    Args:
        dense_results: List of candidate dicts with 1-based 'dense_rank' and 'dense_score'.
        sparse_results: List of candidate dicts with 1-based 'sparse_rank' and 'sparse_score'.
        top_k: Number of fused candidates to return.
        rrf_k: Smoothing constant (default: 60).
        dense_weight: Multiplier for dense vector channel (default: 1.0).
        sparse_weight: Multiplier for sparse lexical channel (default: 1.0).

    Returns:
        List of HybridSearchResult models ordered by rrf_score descending.
    """
    # Key: (doc_id, chunk_id) -> aggregated info dict
    candidates: Dict[Tuple[str, str], Dict[str, Any]] = {}

    # 1. Process Dense Results
    for item in dense_results:
        key = (item["doc_id"], item["chunk_id"])
        rank = item["dense_rank"]
        score = dense_weight / (rrf_k + rank)

        candidates[key] = {
            "chunk_id": item["chunk_id"],
            "doc_id": item["doc_id"],
            "chunk_index": item["chunk_index"],
            "page": item.get("page"),
            "section": item.get("section"),
            "text": item["text"],
            "metadata": item.get("metadata", {}),
            "dense_rank": rank,
            "sparse_rank": None,
            "dense_score": item.get("dense_score"),
            "sparse_score": None,
            "rrf_score": score,
            "found_dense": True,
            "found_sparse": False,
        }

    # 2. Process Sparse Results
    for item in sparse_results:
        key = (item["doc_id"], item["chunk_id"])
        rank = item["sparse_rank"]
        score = sparse_weight / (rrf_k + rank)

        if key in candidates:
            # Found in both channels -> Hybrid!
            cand = candidates[key]
            cand["sparse_rank"] = rank
            cand["sparse_score"] = item.get("sparse_score")
            cand["rrf_score"] += score
            cand["found_sparse"] = True
        else:
            candidates[key] = {
                "chunk_id": item["chunk_id"],
                "doc_id": item["doc_id"],
                "chunk_index": item["chunk_index"],
                "page": item.get("page"),
                "section": item.get("section"),
                "text": item["text"],
                "metadata": item.get("metadata", {}),
                "dense_rank": None,
                "sparse_rank": rank,
                "dense_score": None,
                "sparse_score": item.get("sparse_score"),
                "rrf_score": score,
                "found_dense": False,
                "found_sparse": True,
            }

    # 3. Determine Source Channel & Format Output
    fused_list: List[HybridSearchResult] = []
    for cand in candidates.values():
        if cand["found_dense"] and cand["found_sparse"]:
            source_channel = "hybrid"
        elif cand["found_dense"]:
            source_channel = "dense"
        else:
            source_channel = "sparse"

        result = HybridSearchResult(
            chunk_id=cand["chunk_id"],
            doc_id=cand["doc_id"],
            chunk_index=cand["chunk_index"],
            page=cand["page"],
            section=cand["section"],
            text=cand["text"],
            metadata=cand["metadata"],
            dense_rank=cand["dense_rank"],
            sparse_rank=cand["sparse_rank"],
            dense_score=cand["dense_score"],
            sparse_score=cand["sparse_score"],
            rrf_score=round(cand["rrf_score"], 6),
            source_channel=source_channel,
        )
        fused_list.append(result)

    # 4. Sort descending by RRF score (tie-break by dense_score or sparse_score)
    fused_list.sort(
        key=lambda x: (x.rrf_score, x.dense_score or 0.0, x.sparse_score or 0.0),
        reverse=True,
    )

    return fused_list[:top_k]


def aggregate_subquery_results(
    subquery_results: List[List[HybridSearchResult]],
    top_k: int = 20,
) -> List[HybridSearchResult]:
    """
    Merges candidate lists from multiple decomposed sub-queries with deduplication
    by (doc_id, chunk_id), aggregating by maximum RRF score across sub-queries.
    """
    if not subquery_results:
        return []
    if len(subquery_results) == 1:
        return subquery_results[0][:top_k]

    merged_candidates: Dict[Tuple[str, str], HybridSearchResult] = {}

    for res_list in subquery_results:
        for res in res_list:
            key = (res.doc_id, res.chunk_id)
            if key not in merged_candidates:
                merged_candidates[key] = res.model_copy()
            else:
                existing = merged_candidates[key]
                # Aggregate by maximum RRF score
                if res.rrf_score > existing.rrf_score:
                    merged_candidates[key] = res.model_copy()

    final_list = list(merged_candidates.values())
    final_list.sort(key=lambda x: x.rrf_score, reverse=True)
    return final_list[:top_k]
