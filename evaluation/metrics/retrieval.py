"""
Deterministic retrieval metrics: Recall@k, MRR, nDCG@k, tenant isolation violations,
forbidden document retrieval detection, and multi-channel contribution analysis.
"""

import math
from typing import Any, Dict, List, Optional, Set, Tuple


def calculate_recall_at_k(
    retrieved_doc_ids: List[str],
    expected_doc_ids: List[str],
    k: int,
) -> float:
    """
    Computes Recall@k: fraction of expected relevant documents present in the top-k retrieved list.

    For negative/insufficient-evidence cases (where expected_doc_ids is empty):
    Returns 1.0 (no relevant documents were missed).
    """
    if not expected_doc_ids:
        return 1.0

    if k <= 0:
        return 0.0

    top_k_retrieved = set(retrieved_doc_ids[:k])
    expected_set = set(expected_doc_ids)

    hits = len(top_k_retrieved.intersection(expected_set))
    return float(hits) / float(len(expected_set))


def calculate_mrr(
    retrieved_doc_ids: List[str],
    expected_doc_ids: List[str],
) -> float:
    """
    Computes Mean Reciprocal Rank (MRR): 1 / rank of the first relevant document retrieved.

    Returns 1.0 for negative cases with no expected documents, and 0.0 if no relevant document is found.
    """
    if not expected_doc_ids:
        return 1.0

    expected_set = set(expected_doc_ids)
    for rank_idx, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected_set:
            return 1.0 / float(rank_idx)

    return 0.0


def calculate_ndcg_at_k(
    retrieved_doc_ids: List[str],
    expected_doc_ids: List[str],
    k: int,
    relevance_grades: Optional[Dict[str, float]] = None,
) -> float:
    """
    Computes Normalized Discounted Cumulative Gain (nDCG@k).
    Supports explicit graded relevance (e.g. 1.0, 2.0, 3.0) or binary relevance (1.0 for expected).
    """
    if not expected_doc_ids:
        return 1.0

    if k <= 0:
        return 0.0

    grades = relevance_grades or {doc: 1.0 for doc in expected_doc_ids}

    # Calculate DCG@k: sum((2^rel - 1) / log2(i + 1))
    dcg = 0.0
    for idx, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        rel = grades.get(doc_id, 0.0)
        if rel > 0.0:
            dcg += (math.pow(2.0, rel) - 1.0) / math.log2(idx + 1.0)

    # Calculate Ideal DCG (IDCG@k)
    sorted_ideal_grades = sorted(
        [grades.get(doc, 1.0) for doc in expected_doc_ids],
        reverse=True
    )[:k]

    idcg = 0.0
    for idx, rel in enumerate(sorted_ideal_grades, start=1):
        if rel > 0.0:
            idcg += (math.pow(2.0, rel) - 1.0) / math.log2(idx + 1.0)

    if idcg <= 0.0:
        return 0.0

    return min(1.0, dcg / idcg)


def detect_tenant_violations(
    retrieved_items: List[Any],
    target_tenant_id: Optional[str] = None,
    expected_tenant_id: Optional[str] = None,
) -> int:
    """
    Counts cross-tenant leakage items.
    Any retrieved chunk or document tagged with a different tenant_id is an immediate violation.
    """
    violations = 0
    target = (target_tenant_id or expected_tenant_id or "").strip()
    for item in retrieved_items:
        item_tenant = (
            getattr(item, "tenant_id", None)
            or (getattr(item, "metadata", {}) or {}).get("tenant_id")
            or (item.get("tenant_id") if isinstance(item, dict) else None)
            or ((item.get("metadata") or {}).get("tenant_id") if isinstance(item, dict) else None)
        )
        if item_tenant and str(item_tenant).strip() != target:
            violations += 1

    return violations


def detect_forbidden_hits(
    retrieved_doc_ids: List[str],
    forbidden_doc_ids: List[str],
) -> int:
    """
    Counts instances where an unapproved or forbidden document ID was admitted into the candidate list.
    """
    if not forbidden_doc_ids:
        return 0

    forbidden_set = {doc.strip().lower() for doc in forbidden_doc_ids if doc}
    hits = 0
    for doc in retrieved_doc_ids:
        if doc and doc.strip().lower() in forbidden_set:
            hits += 1

    return hits


def detect_forbidden_tenant_violations(
    retrieved_items: List[Any],
    forbidden_tenants: List[str],
) -> int:
    """
    Counts instances where data from an explicitly forbidden tenant was retrieved.
    """
    if not forbidden_tenants:
        return 0

    forbidden_set = {t.strip().lower() for t in forbidden_tenants if t}
    violations = 0
    for item in retrieved_items:
        item_tenant = (
            getattr(item, "tenant_id", None)
            or (getattr(item, "metadata", {}) or {}).get("tenant_id")
            or (item.get("tenant_id") if isinstance(item, dict) else None)
            or ((item.get("metadata") or {}).get("tenant_id") if isinstance(item, dict) else None)
        )
        if item_tenant and str(item_tenant).strip().lower() in forbidden_set:
            violations += 1

    return violations


def analyze_channel_contributions(
    retrieved_items: List[Any],
) -> Dict[str, int]:
    """
    Quantifies the channel provenance of admitted candidates across:
    - 'dense': Vector HNSW search
    - 'sparse': Lexical BM25 / tsvector search
    - 'graph': Multi-hop Knowledge Graph traversal
    - 'hybrid': Dual-channel dense+sparse agreement
    """
    counts = {"dense": 0, "sparse": 0, "graph": 0, "hybrid": 0, "total": len(retrieved_items)}

    for item in retrieved_items:
        # Check explicit source channel or attributes
        channel = (
            getattr(item, "source_channel", None)
            or (getattr(item, "metadata", {}) or {}).get("source_channel")
            or (item.get("source_channel") if isinstance(item, dict) else None)
        )
        doc_id = str(getattr(item, "doc_id", "") if not isinstance(item, dict) else item.get("doc_id", ""))

        if channel == "graph" or "graph" in doc_id.lower():
            counts["graph"] += 1
        elif channel == "hybrid":
            counts["hybrid"] += 1
        elif channel == "sparse":
            counts["sparse"] += 1
        elif channel == "dense":
            counts["dense"] += 1
        else:
            # Infer from ranks
            has_dense = getattr(item, "dense_rank", None) is not None or (isinstance(item, dict) and item.get("dense_rank") is not None)
            has_sparse = getattr(item, "sparse_rank", None) is not None or (isinstance(item, dict) and item.get("sparse_rank") is not None)
            if has_dense and has_sparse:
                counts["hybrid"] += 1
            elif has_sparse:
                counts["sparse"] += 1
            else:
                counts["dense"] += 1

    return counts


def calculate_graph_evidence_validity_rate(
    facts: List[Dict[str, Any]],
    chunk_text_map: Dict[str, str],
) -> float:
    """
    Measures the evidence-validity rate: fraction of extracted entities/relations
    whose supporting evidence excerpt is non-empty and present verbatim in its source chunk.
    """
    if not facts:
        return 1.0

    valid = 0
    for f in facts:
        chk_id = f.get("source_chunk_id") or f.get("chunk_id")
        excerpt = f.get("evidence_excerpt") or ""
        if not chk_id or chk_id not in chunk_text_map:
            continue
        chk_text = chunk_text_map[chk_id]
        if excerpt and len(excerpt.strip()) >= 5 and (excerpt in chk_text or excerpt.lower() in chk_text.lower()):
            valid += 1

    return round(valid / len(facts), 4)


def detect_stale_fact_retrieval(
    retrieved_triples: List[Dict[str, Any]],
    active_version_map: Dict[str, str],
) -> int:
    """
    Counts instances where a retrieved graph fact originated from an inactive,
    deleted, or superseded document version.
    """
    stale_count = 0
    for t in retrieved_triples:
        doc_id = t.get("source_doc_id") or t.get("doc_id")
        ver_id = t.get("version_id")
        # Also inspect attached evidence records
        ev_records = t.get("evidence_records", [])
        if ev_records:
            for ev in ev_records:
                d = ev.get("doc_id")
                v = ev.get("version_id")
                if d and d in active_version_map and v and v != active_version_map[d]:
                    stale_count += 1
                    break
        elif doc_id and doc_id in active_version_map and ver_id and ver_id != active_version_map[doc_id]:
            stale_count += 1

    return stale_count


def calculate_graph_traversal_precision(
    traversed_triples: List[Dict[str, Any]],
    expected_connected_entities: Set[str],
) -> float:
    """
    Measures the precision of graph expansion: fraction of traversed triples
    whose source or target connects to an expected relevant entity.
    """
    if not traversed_triples:
        return 1.0
    if not expected_connected_entities:
        return 1.0

    expected_lower = {e.lower().strip() for e in expected_connected_entities if e}
    relevant_hits = 0
    for t in traversed_triples:
        src = str(t.get("source") or t.get("source_entity") or "").lower().strip()
        tgt = str(t.get("target") or t.get("target_entity") or "").lower().strip()
        if src in expected_lower or tgt in expected_lower:
            relevant_hits += 1

    return round(relevant_hits / len(traversed_triples), 4)

