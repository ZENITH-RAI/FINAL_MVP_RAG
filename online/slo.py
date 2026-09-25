"""
Service-Level Objectives (SLOs), Operational Safeguards, and Alerting Rules.

Defines documented, environment-configurable targets for the live RAG service
under a controlled-beta envelope (maximum 30 tenants).
"""

from dataclasses import dataclass, field
import os
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ServiceLevelObjectives:
    """
    Configurable Service-Level Objectives (SLOs) and operational limits
    calibrated for a 30-tenant controlled beta.
    """
    # -------------------------------------------------------------------------
    # End-to-End Latency Targets (Milliseconds)
    # -------------------------------------------------------------------------
    latency_p50_ms: float = field(
        default_factory=lambda: float(os.getenv("SLO_LATENCY_P50_MS", "3000.0"))
    )
    latency_p95_ms: float = field(
        default_factory=lambda: float(os.getenv("SLO_LATENCY_P95_MS", "6000.0"))
    )
    latency_p99_ms: float = field(
        default_factory=lambda: float(os.getenv("SLO_LATENCY_P99_MS", "9000.0"))
    )

    # -------------------------------------------------------------------------
    # Per-Phase Latency Budgets (Milliseconds)
    # -------------------------------------------------------------------------
    budget_optimizer_ms: float = field(
        default_factory=lambda: float(os.getenv("SLO_BUDGET_OPTIMIZER_MS", "1500.0"))
    )
    budget_embedding_ms: float = field(
        default_factory=lambda: float(os.getenv("SLO_BUDGET_EMBEDDING_MS", "800.0"))
    )
    budget_dense_ms: float = field(
        default_factory=lambda: float(os.getenv("SLO_BUDGET_DENSE_MS", "1000.0"))
    )
    budget_sparse_ms: float = field(
        default_factory=lambda: float(os.getenv("SLO_BUDGET_SPARSE_MS", "800.0"))
    )
    budget_graph_ms: float = field(
        default_factory=lambda: float(os.getenv("SLO_BUDGET_GRAPH_MS", "1000.0"))
    )
    budget_rerank_ms: float = field(
        default_factory=lambda: float(os.getenv("SLO_BUDGET_RERANK_MS", "1500.0"))
    )
    budget_generation_ms: float = field(
        default_factory=lambda: float(os.getenv("SLO_BUDGET_GENERATION_MS", "5000.0"))
    )
    budget_eval_ms: float = field(
        default_factory=lambda: float(os.getenv("SLO_BUDGET_EVAL_MS", "2500.0"))
    )

    # -------------------------------------------------------------------------
    # Error, Timeout & Fallback Rates (Fraction 0.0 - 1.0)
    # -------------------------------------------------------------------------
    max_error_rate: float = field(
        default_factory=lambda: float(os.getenv("SLO_MAX_ERROR_RATE", "0.01"))  # 1%
    )
    max_timeout_rate: float = field(
        default_factory=lambda: float(os.getenv("SLO_MAX_TIMEOUT_RATE", "0.02"))  # 2%
    )
    max_fallback_rate: float = field(
        default_factory=lambda: float(os.getenv("SLO_MAX_FALLBACK_RATE", "0.05"))  # 5%
    )
    max_queue_wait_ms: float = field(
        default_factory=lambda: float(os.getenv("SLO_MAX_QUEUE_WAIT_MS", "500.0"))
    )

    # -------------------------------------------------------------------------
    # Concurrency & Queue Capacity (Cluster Level)
    # -------------------------------------------------------------------------
    max_concurrent_requests: int = field(
        default_factory=lambda: int(os.getenv("SLO_MAX_CONCURRENT_REQUESTS", "20"))
    )
    max_queued_requests: int = field(
        default_factory=lambda: int(os.getenv("SLO_MAX_QUEUED_REQUESTS", "50"))
    )

    # -------------------------------------------------------------------------
    # Per-Tenant Quotas & Fairness (30-Tenant Beta Envelope)
    # -------------------------------------------------------------------------
    max_tenants_supported: int = field(
        default_factory=lambda: int(os.getenv("SLO_MAX_TENANTS_SUPPORTED", "30"))
    )
    per_tenant_max_concurrent: int = field(
        default_factory=lambda: int(os.getenv("SLO_PER_TENANT_MAX_CONCURRENT", "3"))
    )
    per_tenant_rate_limit_rps: float = field(
        default_factory=lambda: float(os.getenv("SLO_PER_TENANT_RATE_LIMIT_RPS", "5.0"))
    )
    per_tenant_burst_capacity: int = field(
        default_factory=lambda: int(os.getenv("SLO_PER_TENANT_BURST_CAPACITY", "10"))
    )
    per_tenant_max_docs: int = field(
        default_factory=lambda: int(os.getenv("SLO_PER_TENANT_MAX_DOCS", "100"))
    )
    per_tenant_max_corpus_mb: float = field(
        default_factory=lambda: float(os.getenv("SLO_PER_TENANT_MAX_CORPUS_MB", "50.0"))
    )


DEFAULT_SLO = ServiceLevelObjectives()


def check_slo_compliance(
    metrics: Dict[str, Any],
    slo: Optional[ServiceLevelObjectives] = None,
) -> Tuple[bool, List[str]]:
    """
    Evaluates measured metrics against target Service-Level Objectives.
    Returns (is_compliant, list_of_violations).
    """
    target = slo or DEFAULT_SLO
    violations: List[str] = []

    # Check Latencies
    if "latency_p50_ms" in metrics and metrics["latency_p50_ms"] > target.latency_p50_ms:
        violations.append(
            f"E2E Latency p50 exceeded: {metrics['latency_p50_ms']:.1f}ms > {target.latency_p50_ms:.1f}ms"
        )
    if "latency_p95_ms" in metrics and metrics["latency_p95_ms"] > target.latency_p95_ms:
        violations.append(
            f"E2E Latency p95 exceeded: {metrics['latency_p95_ms']:.1f}ms > {target.latency_p95_ms:.1f}ms"
        )
    if "latency_p99_ms" in metrics and metrics["latency_p99_ms"] > target.latency_p99_ms:
        violations.append(
            f"E2E Latency p99 exceeded: {metrics['latency_p99_ms']:.1f}ms > {target.latency_p99_ms:.1f}ms"
        )

    # Check Rates
    if "error_rate" in metrics and metrics["error_rate"] > target.max_error_rate:
        violations.append(
            f"Error rate exceeded: {metrics['error_rate'] * 100:.2f}% > {target.max_error_rate * 100:.2f}%"
        )
    if "timeout_rate" in metrics and metrics["timeout_rate"] > target.max_timeout_rate:
        violations.append(
            f"Timeout rate exceeded: {metrics['timeout_rate'] * 100:.2f}% > {target.max_timeout_rate * 100:.2f}%"
        )
    if "fallback_rate" in metrics and metrics["fallback_rate"] > target.max_fallback_rate:
        violations.append(
            f"Fallback rate exceeded: {metrics['fallback_rate'] * 100:.2f}% > {target.max_fallback_rate * 100:.2f}%"
        )
    if "queue_wait_p95_ms" in metrics and metrics["queue_wait_p95_ms"] > target.max_queue_wait_ms:
        violations.append(
            f"Queue wait p95 exceeded: {metrics['queue_wait_p95_ms']:.1f}ms > {target.max_queue_wait_ms:.1f}ms"
        )

    # Check Per-Phase Latencies
    phase_checks = [
        ("optimizer_latency_p95_ms", target.budget_optimizer_ms, "Optimizer"),
        ("dense_latency_p95_ms", target.budget_dense_ms, "Dense Retrieval"),
        ("sparse_latency_p95_ms", target.budget_sparse_ms, "Sparse Retrieval"),
        ("graph_latency_p95_ms", target.budget_graph_ms, "Graph Retrieval"),
        ("rerank_latency_p95_ms", target.budget_rerank_ms, "Reranking"),
        ("generation_latency_p95_ms", target.budget_generation_ms, "Generation"),
        ("eval_latency_p95_ms", target.budget_eval_ms, "Evaluation"),
    ]
    for key, budget, label in phase_checks:
        if key in metrics and metrics[key] > budget:
            violations.append(f"{label} p95 budget exceeded: {metrics[key]:.1f}ms > {budget:.1f}ms")

    return (len(violations) == 0, violations)


@dataclass
class AlertCondition:
    """Operational alert representation with severity and triggered diagnostic context."""
    alert_name: str
    severity: str  # "CRITICAL", "WARNING", "INFO"
    message: str
    details: Dict[str, Any] = field(default_factory=dict)


def evaluate_operational_alerts(
    error_rate: float,
    timeout_rate: float,
    queue_utilization_ratio: float,
    database_healthy: bool,
    model_service_healthy: bool,
    cross_tenant_violations_count: int,
    slo: Optional[ServiceLevelObjectives] = None,
) -> List[AlertCondition]:
    """
    Evaluates real-time health indicators and triggers alerts for operational safeguard violations.
    """
    target = slo or DEFAULT_SLO
    alerts: List[AlertCondition] = []

    # 1. Tenant Isolation Violation (Severity: CRITICAL)
    if cross_tenant_violations_count > 0:
        alerts.append(
            AlertCondition(
                alert_name="TENANT_ISOLATION_BREACH",
                severity="CRITICAL",
                message=f"Detected {cross_tenant_violations_count} cross-tenant document/chunk leaks!",
                details={"violations_count": cross_tenant_violations_count},
            )
        )

    # 2. Database Dependency Failure (Severity: CRITICAL)
    if not database_healthy:
        alerts.append(
            AlertCondition(
                alert_name="DATABASE_DEPENDENCY_DOWN",
                severity="CRITICAL",
                message="PostgreSQL connection pool or pgvector storage is unreachable.",
                details={"database_healthy": False},
            )
        )

    # 3. Model Dependency Failure (Severity: CRITICAL)
    if not model_service_healthy:
        alerts.append(
            AlertCondition(
                alert_name="MODEL_DEPENDENCY_FAILURE",
                severity="CRITICAL",
                message="External LLM or embedding provider reported unrecoverable failure.",
                details={"model_service_healthy": False},
            )
        )

    # 4. Error Spike Alert (Severity: WARNING or CRITICAL)
    if error_rate > (target.max_error_rate * 3):
        alerts.append(
            AlertCondition(
                alert_name="ERROR_SPIKE_CRITICAL",
                severity="CRITICAL",
                message=f"Critical error spike: {error_rate * 100:.2f}% error rate exceeds threshold ({target.max_error_rate * 100:.2f}%).",
                details={"error_rate": error_rate, "threshold": target.max_error_rate},
            )
        )
    elif error_rate > target.max_error_rate:
        alerts.append(
            AlertCondition(
                alert_name="ERROR_RATE_WARNING",
                severity="WARNING",
                message=f"Error rate {error_rate * 100:.2f}% exceeds SLO target of {target.max_error_rate * 100:.2f}%.",
                details={"error_rate": error_rate, "threshold": target.max_error_rate},
            )
        )

    # 5. Timeout Spike Alert
    if timeout_rate > target.max_timeout_rate:
        alerts.append(
            AlertCondition(
                alert_name="TIMEOUT_SPIKE_WARNING",
                severity="WARNING",
                message=f"Timeout rate {timeout_rate * 100:.2f}% exceeds SLO target of {target.max_timeout_rate * 100:.2f}%.",
                details={"timeout_rate": timeout_rate, "threshold": target.max_timeout_rate},
            )
        )

    # 6. Queue Saturation Alert
    if queue_utilization_ratio >= 0.90:
        alerts.append(
            AlertCondition(
                alert_name="QUEUE_SATURATION_CRITICAL",
                severity="CRITICAL",
                message=f"Request queue is nearly saturated ({queue_utilization_ratio * 100:.1f}% capacity).",
                details={"queue_utilization_ratio": queue_utilization_ratio},
            )
        )
    elif queue_utilization_ratio >= 0.70:
        alerts.append(
            AlertCondition(
                alert_name="QUEUE_UTILIZATION_HIGH",
                severity="WARNING",
                message=f"Request queue utilization high ({queue_utilization_ratio * 100:.1f}% capacity).",
                details={"queue_utilization_ratio": queue_utilization_ratio},
            )
        )

    return alerts
