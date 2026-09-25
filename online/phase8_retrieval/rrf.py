"""
Reciprocal Rank Fusion (RRF) and Multi-Subquery Aggregation.
Implements mathematically grounded multi-channel fusion:
RRF_Score(d) = sum_{m in {dense, sparse, graph}} (weight_m / (k + rank_m(d)))
Deduplicates strictly using (tenant_id, doc_id, chunk_id).
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

try:
    from .schemas import ChannelType, HybridSearchResult
except (ImportError, ValueError):
    from schemas import ChannelType, HybridSearchResult

logger = logging.getLogger(__name__)


def compute_adaptive_weights(
    query: str,
    base_dense: float = 1.0,
    base_sparse: float = 1.0,
    base_graph: float = 1.0,
    enable_adaptive: bool = True,
    is_sparse_fallback: bool = False,
) -> Tuple[float, float, float]:
    """
    Dynamically scales configured base weights (base_dense, base_sparse, base_graph)
    based on query signals when enable_adaptive is True.

    Rules:
      - Exact queries (quotes, section/article anchors, numbers/currencies, identifiers):
        Boost sparse (lexical) weight (x1.3 - x1.6) and scale dense down (x0.7 - x0.9).
      - Multi-hop / entity relational queries (relationship, connect, between, impact of, related to):
        Boost graph weight (x1.4).
      - Conceptual/exploratory queries (how, why, explain, summarize, compare):
        Boost dense (vector) weight (x1.4) and scale sparse down (x0.8).
      - Fallback sparse queries:
        If sparse search had to fall back to broader matching, damp sparse weight and boost dense weight.
      - If enable_adaptive is False or query is balanced: returns (base_dense, base_sparse, base_graph).

    Returns:
        Tuple of (dense_weight, sparse_weight, graph_weight).
    """
    if not enable_adaptive or not query or not query.strip():
        return float(base_dense), float(base_sparse), float(base_graph)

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
    has_explanatory = bool(re.search(r'\b(how|why|explain|describe|summarize|overview|definition)\b', q_lower))
    semantic_score = 2 if has_explanatory else 0

    # 3. Graph Relational Signals
    has_relational = bool(re.search(r'\b(relationship|connected|connects|between|impact of|link|related to|causes|leads to)\b', q_lower))
    graph_score = 2 if has_relational else 0

    dense_factor = 1.0
    sparse_factor = 1.0
    graph_factor = 1.0

    if lexical_score >= 2 and semantic_score == 0:
        dense_factor, sparse_factor = 0.8, 1.4
    elif semantic_score >= 2 and lexical_score == 0:
        dense_factor, sparse_factor = 1.4, 0.8
    elif lexical_score >= 2 and semantic_score > 0:
        dense_factor, sparse_factor = 0.9, 1.2

    if graph_score >= 2:
        graph_factor = 1.4

    if is_sparse_fallback:
        # Fallback sparse search is less reliable; damp sparse factor and preserve/boost dense
        sparse_factor = min(sparse_factor, 0.6)
        dense_factor = max(dense_factor, 1.2)

    dense_w = round(base_dense * dense_factor, 4)
    sparse_w = round(base_sparse * sparse_factor, 4)
    graph_w = round(base_graph * graph_factor, 4)

    return dense_w, sparse_w, graph_w


def reciprocal_rank_fusion(
    dense_results: List[Dict[str, Any]],
    sparse_results: List[Dict[str, Any]],
    graph_results: Optional[List[Dict[str, Any]]] = None,
    top_k: int = 20,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    graph_weight: float = 1.0,
) -> List[HybridSearchResult]:
    """
    Fuses ranked candidate lists from Dense, Sparse, and Graph channels using Weighted RRF.
    Deduplicates strictly using (tenant_id, doc_id, chunk_id).

    Formula:
        RRF_Score(d) = sum_{m in {dense, sparse, graph}} (weight_m / (rrf_k + rank_m(d)))
    """
    # Key: (tenant_id, doc_id, version_id, chunk_id) -> aggregated candidate dict
    candidates: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}

    # Helper to resolve candidate identity key
    def _make_key(item: Dict[str, Any]) -> Tuple[str, str, str, str]:
        t_id = str(item.get("tenant_id") or "").strip()
        d_id = str(item.get("doc_id") or "").strip()
        v_id = str(item.get("version_id") or item.get("metadata", {}).get("version_id") or "v1").strip()
        c_id = str(item.get("chunk_id") or "").strip()
        return (t_id, d_id, v_id, c_id)

    # 1. Process Dense Results
    for item in dense_results:
        key = _make_key(item)
        rank = item["dense_rank"]
        score = dense_weight / (rrf_k + rank)

        candidates[key] = {
            "chunk_id": item["chunk_id"],
            "doc_id": item["doc_id"],
            "tenant_id": key[0],
            "version_id": key[2],
            "chunk_index": item.get("chunk_index", 0),
            "page": item.get("page"),
            "section": item.get("section"),
            "text": item["text"],
            "metadata": item.get("metadata", {}),
            "dense_rank": rank,
            "sparse_rank": None,
            "graph_rank": None,
            "dense_score": item.get("dense_score"),
            "sparse_score": None,
            "graph_score": None,
            "rrf_score": score,
            "found_dense": True,
            "found_sparse": False,
            "found_graph": False,
        }

    # 2. Process Sparse Results
    for item in sparse_results:
        key = _make_key(item)
        rank = item["sparse_rank"]
        is_fb = bool(item.get("is_fallback", False))
        # Candidate-level reliability: fallback sparse results are discounted so partial matches cannot override strong dense evidence
        cand_sparse_w = sparse_weight * (0.5 if is_fb else 1.0)
        score = cand_sparse_w / (rrf_k + rank)

        if key in candidates:
            cand = candidates[key]
            cand["sparse_rank"] = rank
            cand["sparse_score"] = item.get("sparse_score")
            cand["rrf_score"] += score
            cand["found_sparse"] = True
            if is_fb:
                cand["sparse_is_fallback"] = True
        else:
            candidates[key] = {
                "chunk_id": item["chunk_id"],
                "doc_id": item["doc_id"],
                "tenant_id": key[0],
                "version_id": key[2],
                "chunk_index": item.get("chunk_index", 0),
                "page": item.get("page"),
                "section": item.get("section"),
                "text": item["text"],
                "metadata": item.get("metadata", {}),
                "dense_rank": None,
                "sparse_rank": rank,
                "graph_rank": None,
                "dense_score": None,
                "sparse_score": item.get("sparse_score"),
                "graph_score": None,
                "rrf_score": score,
                "found_dense": False,
                "found_sparse": True,
                "found_graph": False,
                "sparse_is_fallback": is_fb,
            }

    # 3. Process Graph Results (Evidence-Based RRF, not arbitrary constants)
    if graph_results:
        for idx, item in enumerate(graph_results, start=1):
            key = _make_key(item)
            rank = item.get("graph_rank", idx)
            score = graph_weight / (rrf_k + rank)

            if key in candidates:
                cand = candidates[key]
                cand["graph_rank"] = rank
                cand["graph_score"] = item.get("graph_score")
                cand["rrf_score"] += score
                cand["found_graph"] = True
            else:
                candidates[key] = {
                    "chunk_id": item["chunk_id"],
                    "doc_id": item["doc_id"],
                    "tenant_id": key[0],
                    "version_id": key[2],
                    "chunk_index": item.get("chunk_index", 0),
                    "page": item.get("page"),
                    "section": item.get("section"),
                    "text": item["text"],
                    "metadata": item.get("metadata", {}),
                    "dense_rank": None,
                    "sparse_rank": None,
                    "graph_rank": rank,
                    "dense_score": None,
                    "sparse_score": None,
                    "graph_score": item.get("graph_score"),
                    "rrf_score": score,
                    "found_dense": False,
                    "found_sparse": False,
                    "found_graph": True,
                }

    # 4. Determine Multi-Channel Provenance
    fused_list: List[HybridSearchResult] = []
    for cand in candidates.values():
        channels_found = sum([cand["found_dense"], cand["found_sparse"], cand["found_graph"]])

        if channels_found > 1:
            source_channel = "hybrid"
        elif cand["found_graph"]:
            source_channel = "graph"
        elif cand["found_dense"]:
            source_channel = "dense"
        else:
            source_channel = "sparse"

        result = HybridSearchResult(
            chunk_id=cand["chunk_id"],
            doc_id=cand["doc_id"],
            tenant_id=cand["tenant_id"],
            version_id=cand.get("version_id"),
            chunk_index=cand["chunk_index"],
            page=cand["page"],
            section=cand["section"],
            text=cand["text"],
            metadata=cand["metadata"],
            dense_rank=cand["dense_rank"],
            sparse_rank=cand["sparse_rank"],
            graph_rank=cand["graph_rank"],
            dense_score=cand["dense_score"],
            sparse_score=cand["sparse_score"],
            graph_score=cand["graph_score"],
            rrf_score=round(cand["rrf_score"], 6),
            source_channel=source_channel,
        )
        fused_list.append(result)

    # 5. Sort descending by RRF score (tie-break by channel scores)
    fused_list.sort(
        key=lambda x: (
            x.rrf_score,
            x.dense_score or 0.0,
            x.sparse_score or 0.0,
            x.graph_score or 0.0,
        ),
        reverse=True,
    )

    return fused_list[:top_k]


def aggregate_subquery_results(
    subquery_results: List[List[HybridSearchResult]],
    top_k: int = 20,
) -> List[HybridSearchResult]:
    """
    Merges candidate lists from multiple decomposed sub-queries with deduplication
    by (tenant_id, doc_id, version_id, chunk_id), aggregating by maximum RRF score across sub-queries.
    """
    if not subquery_results:
        return []
    if len(subquery_results) == 1:
        return subquery_results[0][:top_k]

    merged_candidates: Dict[Tuple[str, str, str, str], HybridSearchResult] = {}

    for res_list in subquery_results:
        for res in res_list:
            v_id = getattr(res, "version_id", None) or res.metadata.get("version_id", "v1")
            key = (res.tenant_id, res.doc_id, str(v_id), res.chunk_id)
            if key not in merged_candidates:
                merged_candidates[key] = res.model_copy()
            else:
                existing = merged_candidates[key]
                if res.rrf_score > existing.rrf_score:
                    merged_candidates[key] = res.model_copy()

    final_list = list(merged_candidates.values())
    final_list.sort(key=lambda x: x.rrf_score, reverse=True)
    return final_list[:top_k]
