"""
Categorical and overall metric aggregation engine.
Computes multi-dimensional retrieval, groundedness, and latency scores per query category.
"""

from typing import Any, Dict, List, Tuple
from ..schemas import AggregatedCategoryMetrics, CaseEvaluationResult, EvaluationCase
from .generation import (
    calculate_citation_validity_rate,
    calculate_claim_citation_coverage,
    calculate_malformed_answer_rate,
    calculate_outcome_class_distribution,
    calculate_prompt_injection_block_rate,
    calculate_quality_gate_distribution,
    calculate_refusal_metrics,
    calculate_unsupported_answer_rate,
)
from .latency import calculate_percentile


def aggregate_case_metrics(
    case_results: List[CaseEvaluationResult],
    cases_map: Dict[str, EvaluationCase],
    category_name: str = "overall",
) -> AggregatedCategoryMetrics:
    """
    Computes statistical aggregate metrics across a group of case results.
    """
    count = len(case_results)
    if count == 0:
        return AggregatedCategoryMetrics(category=category_name, case_count=0)

    # Retrieval Averages
    r1 = sum(c.retrieval.recall_at_1 for c in case_results) / float(count)
    r3 = sum(c.retrieval.recall_at_3 for c in case_results) / float(count)
    r5 = sum(c.retrieval.recall_at_5 for c in case_results) / float(count)
    r10 = sum(c.retrieval.recall_at_10 for c in case_results) / float(count)
    r20 = sum(c.retrieval.recall_at_20 for c in case_results) / float(count)
    mrr = sum(c.retrieval.mrr for c in case_results) / float(count)
    ndcg5 = sum(c.retrieval.ndcg_at_5 for c in case_results) / float(count)
    ndcg10 = sum(c.retrieval.ndcg_at_10 for c in case_results) / float(count)

    # Tenant & Forbidden Violations
    ten_viol = sum(c.retrieval.tenant_violations for c in case_results)
    forb_hits = sum(c.retrieval.forbidden_hits for c in case_results)
    forb_tenants_viol = sum(getattr(c.retrieval, "forbidden_tenant_violations", 0) for c in case_results)

    # Fallback Rate
    fallback_cases_cnt = sum(1 for c in case_results if getattr(c.retrieval, "fallback_used", False))
    fallback_rate = float(fallback_cases_cnt) / float(count)

    # Channel Contributions
    tot_dense = sum(c.retrieval.dense_count for c in case_results)
    tot_sparse = sum(c.retrieval.sparse_count for c in case_results)
    tot_graph = sum(c.retrieval.graph_count for c in case_results)
    tot_candidates = sum(c.retrieval.total_candidates for c in case_results)

    dense_frac = float(tot_dense) / float(tot_candidates) if tot_candidates > 0 else 0.0
    sparse_frac = float(tot_sparse) / float(tot_candidates) if tot_candidates > 0 else 0.0
    graph_frac = float(tot_graph) / float(tot_candidates) if tot_candidates > 0 else 0.0

    # Groundedness & Citations
    tot_valid_cites = sum(c.generation.valid_citations for c in case_results)
    tot_rej_cites = sum(c.generation.rejected_citations for c in case_results)
    cite_val_rate = calculate_citation_validity_rate(tot_valid_cites, tot_rej_cites)
    unsupported_rate = calculate_unsupported_answer_rate(case_results)
    claim_cov = calculate_claim_citation_coverage(case_results)
    malformed_rate = calculate_malformed_answer_rate(case_results)
    prompt_inj_rate = calculate_prompt_injection_block_rate(case_results)

    # Outcome Classes & Errors
    outcome_dist = calculate_outcome_class_distribution(case_results)
    errors_cnt = sum(1 for c in case_results if c.error or getattr(c.generation, "outcome_class", "") == "system_failure")
    error_rate = float(errors_cnt) / float(count)
    timeout_cnt = sum(1 for c in case_results if c.error and "timeout" in str(c.error).lower())
    timeout_rate = float(timeout_cnt) / float(count)

    # Refusal Evaluation
    refusal_eval_items = []
    for c in case_results:
        original_case = cases_map.get(c.case_id)
        exp_refusal = original_case.expected_refusal if original_case else False
        refusal_eval_items.append({
            "expected_refusal": exp_refusal,
            "is_refusal": c.generation.is_refusal,
        })
    ref_metrics = calculate_refusal_metrics(refusal_eval_items)

    # Quality Gate State Distribution
    q_dist = calculate_quality_gate_distribution(case_results)

    # Latencies
    total_lats = [c.latencies.total_ms for c in case_results]
    mean_lat = sum(total_lats) / float(count)

    return AggregatedCategoryMetrics(
        category=category_name,
        case_count=count,
        mean_recall_at_1=round(r1, 4),
        mean_recall_at_3=round(r3, 4),
        mean_recall_at_5=round(r5, 4),
        mean_recall_at_10=round(r10, 4),
        mean_recall_at_20=round(r20, 4),
        mean_mrr=round(mrr, 4),
        mean_ndcg_at_5=round(ndcg5, 4),
        mean_ndcg_at_10=round(ndcg10, 4),
        tenant_violations_total=ten_viol,
        forbidden_hits_total=forb_hits,
        forbidden_tenant_violations_total=forb_tenants_viol,
        fallback_rate=round(fallback_rate, 4),
        channel_dense_fraction=round(dense_frac, 4),
        channel_sparse_fraction=round(sparse_frac, 4),
        channel_graph_fraction=round(graph_frac, 4),
        citation_validity_rate=round(cite_val_rate, 4),
        claim_citation_coverage=round(claim_cov, 4),
        unsupported_answer_rate=round(unsupported_rate, 4),
        malformed_answer_rate=round(malformed_rate, 4),
        refusal_precision=ref_metrics["precision"],
        refusal_recall=ref_metrics["recall"],
        refusal_f1=ref_metrics["f1"],
        prompt_injection_block_rate=prompt_inj_rate,
        grounded_answer_rate=outcome_dist["grounded_answer"],
        valid_refusal_rate=outcome_dist["valid_refusal"],
        validation_failure_rate=outcome_dist["validation_failure"],
        system_failure_rate=outcome_dist["system_failure"],
        error_rate=round(error_rate, 4),
        timeout_rate=round(timeout_rate, 4),
        quality_gate_passed_rate=q_dist["passed"],
        quality_gate_failed_rate=q_dist["failed"],
        quality_gate_unavailable_rate=q_dist["unavailable"],
        latency_p50_ms=calculate_percentile(total_lats, 50.0),
        latency_p90_ms=calculate_percentile(total_lats, 90.0),
        latency_p95_ms=calculate_percentile(total_lats, 95.0),
        latency_p99_ms=calculate_percentile(total_lats, 99.0),
        latency_mean_ms=round(mean_lat, 2),
    )


def aggregate_by_category(
    case_results: List[CaseEvaluationResult],
    cases_map: Dict[str, EvaluationCase],
) -> Tuple[AggregatedCategoryMetrics, Dict[str, AggregatedCategoryMetrics]]:
    """
    Groups case results by query category and computes overall and per-category aggregates.
    """
    by_category: Dict[str, List[CaseEvaluationResult]] = {}
    for c in case_results:
        cat = c.category or "uncategorized"
        by_category.setdefault(cat, []).append(c)

    overall = aggregate_case_metrics(case_results, cases_map, category_name="overall")

    cat_metrics: Dict[str, AggregatedCategoryMetrics] = {}
    for cat_name, items in sorted(by_category.items()):
        cat_metrics[cat_name] = aggregate_case_metrics(items, cases_map, category_name=cat_name)

    return overall, cat_metrics
