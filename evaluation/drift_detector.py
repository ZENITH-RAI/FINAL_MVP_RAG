"""
Quality Drift Detection and Statistical Regression Flagging for RAG Operations.
"""

from datetime import datetime, timezone
import math
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DriftMetricShift(BaseModel):
    """Represents a measured shift in a discrete operational quality metric."""
    metric_name: str
    baseline_value: float
    current_value: float
    delta: float
    relative_change_pct: float
    is_regression: bool
    is_statistically_significant: bool
    sample_count: int
    severity: str = "none"  # "none", "warning", "critical"
    message: str


class DriftSliceReport(BaseModel):
    """Quality drift diagnostics for an individual slice (e.g. category, corpus version, language)."""
    slice_dimension: str
    slice_value: str
    sample_count: int
    shifts: List[DriftMetricShift] = Field(default_factory=list)
    has_actionable_regression: bool = False
    has_weak_signals: bool = False


class QualityDriftReport(BaseModel):
    """Comprehensive multi-dimensional quality drift diagnostic report."""
    report_id: str
    tenant_id: str
    generated_at: str
    baseline_count: int
    current_count: int
    overall_shifts: List[DriftMetricShift] = Field(default_factory=list)
    slice_reports: Dict[str, DriftSliceReport] = Field(default_factory=dict)
    critical_regressions: List[str] = Field(default_factory=list)
    action_required: bool = False


class QualityDriftDetector:
    """
    Detects meaningful quality shifts across telemetry and user feedback records.
    Distinguishes statistically weak signals (sample size N < min_samples) from actionable regressions.
    """

    DEFAULT_TOLERANCES = {
        "refusal_rate": 0.05,            # max 5% increase in refusal rate
        "citation_validity_rate": 0.02,  # max 2% decline in citation validity
        "negative_feedback_rate": 0.05,  # max 5% increase in negative feedback
        "cache_hit_rate": 0.10,          # max 10% drop in cache hits
        "latency_p90_ms": 500.0,         # max 500ms latency increase
    }

    def __init__(
        self,
        min_sample_size: int = 10,
        tolerances: Optional[Dict[str, float]] = None,
    ):
        self.min_sample_size = min_sample_size
        self.tolerances = {**self.DEFAULT_TOLERANCES, **(tolerances or {})}

    def detect_drift(
        self,
        current_records: List[Dict[str, Any]],
        baseline_records: List[Dict[str, Any]],
        tenant_id: str = "default",
    ) -> QualityDriftReport:
        """
        Analyzes current operational records against baseline records.
        """
        now_str = datetime.now(timezone.utc).isoformat()
        report_id = f"drift_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{tenant_id}"

        # 1. Filter by tenant_id
        t_curr = [r for r in current_records if (r.get("tenant_id") or "default") == tenant_id]
        t_base = [r for r in baseline_records if (r.get("tenant_id") or "default") == tenant_id]

        curr_stats = self._compute_aggregate_metrics(t_curr)
        base_stats = self._compute_aggregate_metrics(t_base)

        overall_shifts: List[DriftMetricShift] = []
        critical_regressions: List[str] = []

        # 2. Check Overall Metric Shifts
        shifts_to_evaluate = [
            ("citation_validity_rate", "lower_is_worse", self.tolerances["citation_validity_rate"]),
            ("refusal_rate", "higher_is_worse", self.tolerances["refusal_rate"]),
            ("negative_feedback_rate", "higher_is_worse", self.tolerances["negative_feedback_rate"]),
            ("latency_p90_ms", "higher_is_worse", self.tolerances["latency_p90_ms"]),
            ("cache_hit_rate", "lower_is_worse", self.tolerances["cache_hit_rate"]),
        ]

        for metric_name, direction, tol in shifts_to_evaluate:
            shift = self._evaluate_metric_shift(
                metric_name=metric_name,
                base_val=base_stats.get(metric_name, 0.0),
                curr_val=curr_stats.get(metric_name, 0.0),
                direction=direction,
                tolerance=tol,
                curr_n=len(t_curr),
                base_n=len(t_base),
            )
            overall_shifts.append(shift)
            if shift.is_regression and shift.is_statistically_significant:
                critical_regressions.append(shift.message)

        # 3. Sliced Reports (by category, corpus_version, model_version, language)
        slice_reports: Dict[str, DriftSliceReport] = {}
        dimensions = ["category", "corpus_version", "model_version", "language"]

        for dim in dimensions:
            all_vals = set(r.get(dim) for r in (t_curr + t_base) if r.get(dim))
            for val in all_vals:
                dim_curr = [r for r in t_curr if r.get(dim) == val]
                dim_base = [r for r in t_base if r.get(dim) == val]

                if not dim_curr and not dim_base:
                    continue

                d_curr_stats = self._compute_aggregate_metrics(dim_curr)
                d_base_stats = self._compute_aggregate_metrics(dim_base)

                dim_shifts: List[DriftMetricShift] = []
                for metric_name, direction, tol in shifts_to_evaluate:
                    s = self._evaluate_metric_shift(
                        metric_name=metric_name,
                        base_val=d_base_stats.get(metric_name, 0.0),
                        curr_val=d_curr_stats.get(metric_name, 0.0),
                        direction=direction,
                        tolerance=tol,
                        curr_n=len(dim_curr),
                        base_n=len(dim_base),
                    )
                    dim_shifts.append(s)

                actionable = any(s.is_regression and s.is_statistically_significant for s in dim_shifts)
                weak = any(s.is_regression and not s.is_statistically_significant for s in dim_shifts)

                slice_key = f"{dim}={val}"
                slice_reports[slice_key] = DriftSliceReport(
                    slice_dimension=dim,
                    slice_value=str(val),
                    sample_count=len(dim_curr),
                    shifts=dim_shifts,
                    has_actionable_regression=actionable,
                    has_weak_signals=weak,
                )

        action_required = len(critical_regressions) > 0

        return QualityDriftReport(
            report_id=report_id,
            tenant_id=tenant_id,
            generated_at=now_str,
            baseline_count=len(t_base),
            current_count=len(t_curr),
            overall_shifts=overall_shifts,
            slice_reports=slice_reports,
            critical_regressions=critical_regressions,
            action_required=action_required,
        )

    def _compute_aggregate_metrics(self, records: List[Dict[str, Any]]) -> Dict[str, float]:
        """Calculates mean/p90 metrics for a list of telemetry/feedback records."""
        n = len(records)
        if n == 0:
            return {
                "citation_validity_rate": 1.0,
                "refusal_rate": 0.0,
                "negative_feedback_rate": 0.0,
                "latency_p90_ms": 0.0,
                "cache_hit_rate": 0.0,
            }

        refusals = sum(1 for r in records if r.get("is_refusal") is True or r.get("refusal") is True)
        citation_validity_sum = 0.0
        for r in records:
            if "citation_valid" in r:
                citation_validity_sum += 1.0 if r["citation_valid"] else 0.0
            elif "citation_validity_rate" in r:
                citation_validity_sum += float(r["citation_validity_rate"])
            else:
                citation_validity_sum += 1.0
        cache_hits = sum(
            1 for r in records
            if (r.get("telemetry") or {}).get("cached") is True
            or r.get("cached") is True
            or r.get("cache_hit") is True
        )

        # Negative feedback count: rating <= 2 or explicit issue_type
        negative_fb = sum(
            1 for r in records
            if (r.get("rating") is not None and int(r["rating"]) <= 2)
            or r.get("issue_type") is not None
        )

        # Extract latencies
        latencies: List[float] = []
        for r in records:
            tot = (
                (r.get("telemetry") or {}).get("total_latency_ms")
                or (r.get("stage_latencies") or {}).get("total_ms")
                or r.get("latency_ms")
            )
            if tot is not None:
                latencies.append(float(tot))

        latencies.sort()
        p90_idx = int(math.ceil(0.90 * len(latencies))) - 1 if latencies else 0
        p90_latency = latencies[p90_idx] if latencies else 0.0

        return {
            "citation_validity_rate": round(citation_validity_sum / n, 4),
            "refusal_rate": round(refusals / n, 4),
            "negative_feedback_rate": round(negative_fb / n, 4),
            "latency_p90_ms": round(p90_latency, 2),
            "cache_hit_rate": round(cache_hits / n, 4),
        }

    def _evaluate_metric_shift(
        self,
        metric_name: str,
        base_val: float,
        curr_val: float,
        direction: str,  # "higher_is_worse" or "lower_is_worse"
        tolerance: float,
        curr_n: int,
        base_n: int,
    ) -> DriftMetricShift:
        delta = round(curr_val - base_val, 4)
        rel_change = round(((curr_val - base_val) / max(1e-6, abs(base_val))) * 100.0, 2)

        # Statistical significance: requires minimum sample count in both current & baseline
        stat_sig = (curr_n >= self.min_sample_size) and (base_n >= self.min_sample_size)

        is_reg = False
        if direction == "higher_is_worse":
            is_reg = delta > tolerance
        else:  # lower_is_worse
            is_reg = (-delta) > tolerance

        severity = "none"
        if is_reg:
            severity = "critical" if stat_sig else "warning"

        if stat_sig:
            if is_reg:
                msg = f"ACTIONABLE REGRESSION in {metric_name}: changed by {delta:+.4f} ({rel_change:+.1f}%), exceeding tolerance {tolerance:.4f} (N={curr_n})"
            else:
                msg = f"{metric_name} stable within tolerance ({curr_val:.4f} vs base {base_val:.4f})"
        else:
            if is_reg:
                msg = f"POTENTIAL DRIFT in {metric_name} (Statistically weak: sample size N={curr_n} < {self.min_sample_size})"
            else:
                msg = f"{metric_name} within tolerance (Statistically weak: N={curr_n} < {self.min_sample_size})"

        return DriftMetricShift(
            metric_name=metric_name,
            baseline_value=base_val,
            current_value=curr_val,
            delta=delta,
            relative_change_pct=rel_change,
            is_regression=is_reg,
            is_statistically_significant=stat_sig,
            sample_count=curr_n,
            severity=severity,
            message=msg,
        )
