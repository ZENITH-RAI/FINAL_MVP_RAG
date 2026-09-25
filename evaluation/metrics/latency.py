"""
Latency calculation utilities: percentiles (p50, p90, p99), mean, max across sub-phases.
"""

from typing import Any, Dict, List


def calculate_percentile(values: List[float], percentile: float) -> float:
    """
    Calculates the given percentile (0 to 100) of a list of floats using linear interpolation.
    """
    if not values:
        return 0.0

    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (percentile / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    d = k - f
    return round(sorted_vals[f] + d * (sorted_vals[c] - sorted_vals[f]), 2)


def summarize_latencies(latencies: List[float]) -> Dict[str, float]:
    """
    Summarizes a latency distribution into p50, p90, p95, p99, mean, and max.
    """
    if not latencies:
        return {"p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0, "max": 0.0}

    mean_val = sum(latencies) / float(len(latencies))
    return {
        "p50": calculate_percentile(latencies, 50.0),
        "p90": calculate_percentile(latencies, 90.0),
        "p95": calculate_percentile(latencies, 95.0),
        "p99": calculate_percentile(latencies, 99.0),
        "mean": round(mean_val, 2),
        "max": round(max(latencies), 2),
    }


def aggregate_subphase_latencies(case_results: List[Any]) -> Dict[str, Dict[str, float]]:
    """
    Computes summary latency statistics across all 9 online sub-phases.
    """
    phases = [
        "embedding_ms",
        "dense_retrieval_ms",
        "sparse_retrieval_ms",
        "graph_traversal_ms",
        "fusion_ms",
        "reranking_ms",
        "context_assembly_ms",
        "generation_ms",
        "evaluation_ms",
        "total_ms",
    ]

    records: Dict[str, List[float]] = {p: [] for p in phases}

    for c in case_results:
        lat = getattr(c, "latencies", None)
        if not lat:
            continue
        for p in phases:
            records[p].append(float(getattr(lat, p, 0.0)))

    return {p: summarize_latencies(records[p]) for p in phases}
