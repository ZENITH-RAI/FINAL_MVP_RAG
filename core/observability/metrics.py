"""
Thread-Safe Prometheus & OpenMetrics Compatible Metrics Registry for RAG Platform.

Supports:
- Monotonic Counters (traffic, errors, retries, timeouts, fallbacks, citations, cache events)
- Instantaneous Gauges (concurrency, queue depth, health status)
- Binned Histograms (phase and request latencies with p50, p90, p95, p99 percentiles)
- OpenMetrics / Prometheus standard text exposition format
"""

from collections import defaultdict
from enum import Enum
import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple


class MetricType(str, Enum):
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"


def _format_labels(labels: Optional[Dict[str, Any]]) -> str:
    """Formats labels dictionary as standard Prometheus label string: {k="v",...}."""
    if not labels:
        return ""
    sorted_pairs = sorted(labels.items(), key=lambda x: str(x[0]))
    items = []
    for k, v in sorted_pairs:
        # Escape quotes and backslashes in label values
        clean_v = str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        items.append(f'{k}="{clean_v}"')
    return "{" + ",".join(items) + "}"


class Counter:
    """Thread-safe monotonic counter."""
    def __init__(self, name: str, help_text: str):
        self.name = name
        self.help_text = help_text
        self._values: Dict[str, float] = defaultdict(float)
        self._lock = threading.Lock()

    def inc(self, value: float = 1.0, labels: Optional[Dict[str, Any]] = None) -> None:
        if value < 0:
            raise ValueError("Counter cannot be decremented")
        lbl_key = _format_labels(labels)
        with self._lock:
            self._values[lbl_key] += value

    def get(self, labels: Optional[Dict[str, Any]] = None) -> float:
        lbl_key = _format_labels(labels)
        with self._lock:
            return self._values.get(lbl_key, 0.0)

    def get_all(self) -> Dict[str, float]:
        with self._lock:
            return dict(self._values)

    def reset(self) -> None:
        with self._lock:
            self._values.clear()


class Gauge:
    """Thread-safe instantaneous gauge."""
    def __init__(self, name: str, help_text: str):
        self.name = name
        self.help_text = help_text
        self._values: Dict[str, float] = defaultdict(float)
        self._lock = threading.Lock()

    def set(self, value: float, labels: Optional[Dict[str, Any]] = None) -> None:
        lbl_key = _format_labels(labels)
        with self._lock:
            self._values[lbl_key] = float(value)

    def inc(self, value: float = 1.0, labels: Optional[Dict[str, Any]] = None) -> None:
        lbl_key = _format_labels(labels)
        with self._lock:
            self._values[lbl_key] += value

    def dec(self, value: float = 1.0, labels: Optional[Dict[str, Any]] = None) -> None:
        lbl_key = _format_labels(labels)
        with self._lock:
            self._values[lbl_key] -= value

    def get(self, labels: Optional[Dict[str, Any]] = None) -> float:
        lbl_key = _format_labels(labels)
        with self._lock:
            return self._values.get(lbl_key, 0.0)

    def get_all(self) -> Dict[str, float]:
        with self._lock:
            return dict(self._values)

    def reset(self) -> None:
        with self._lock:
            self._values.clear()


DEFAULT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)


class Histogram:
    """Thread-safe histogram with bucket tracking and sample percentile calculation."""
    def __init__(self, name: str, help_text: str, buckets: Tuple[float, ...] = DEFAULT_BUCKETS):
        self.name = name
        self.help_text = help_text
        self.buckets = sorted(list(buckets))
        self._counts: Dict[str, int] = defaultdict(int)
        self._sums: Dict[str, float] = defaultdict(float)
        self._bucket_counts: Dict[str, Dict[float, int]] = defaultdict(lambda: defaultdict(int))
        self._samples: Dict[str, List[float]] = defaultdict(list)
        self._lock = threading.Lock()

    def observe(self, value: float, labels: Optional[Dict[str, Any]] = None) -> None:
        lbl_key = _format_labels(labels)
        val = float(value)
        with self._lock:
            self._counts[lbl_key] += 1
            self._sums[lbl_key] += val
            for b in self.buckets:
                if val <= b:
                    self._bucket_counts[lbl_key][b] += 1
            # Maintain bounded samples list for exact percentile calculation
            s_list = self._samples[lbl_key]
            if len(s_list) < 2000:
                s_list.append(val)
            else:
                s_list.pop(0)
                s_list.append(val)

    def get_count(self, labels: Optional[Dict[str, Any]] = None) -> int:
        lbl_key = _format_labels(labels)
        with self._lock:
            return self._counts.get(lbl_key, 0)

    def get_sum(self, labels: Optional[Dict[str, Any]] = None) -> float:
        lbl_key = _format_labels(labels)
        with self._lock:
            return self._sums.get(lbl_key, 0.0)

    def get_percentile(self, percentile: float, labels: Optional[Dict[str, Any]] = None) -> float:
        """Computes percentile [0.0 - 1.0] or [0.0 - 100.0], e.g. 0.50 or 50.0 for p50."""
        if percentile > 1.0:
            percentile = percentile / 100.0
        lbl_key = _format_labels(labels)
        with self._lock:
            samples = sorted(self._samples.get(lbl_key, []))
            if not samples:
                return 0.0
            k = (len(samples) - 1) * percentile
            f = math.floor(k)
            c = math.ceil(k)
            if f == c:
                return samples[int(k)]
            d0 = samples[int(f)] * (c - k)
            d1 = samples[int(c)] * (k - f)
            return round(d0 + d1, 4)

    def get_stats(self, labels: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        lbl_key = _format_labels(labels)
        with self._lock:
            count = self._counts.get(lbl_key, 0)
            total = self._sums.get(lbl_key, 0.0)
            p50 = self.get_percentile(0.50, labels)
            p90 = self.get_percentile(0.90, labels)
            p95 = self.get_percentile(0.95, labels)
            p99 = self.get_percentile(0.99, labels)
            return {
                "count": count,
                "sum": round(total, 4),
                "p50": p50,
                "p90": p90,
                "p95": p95,
                "p99": p99,
            }

    def reset(self) -> None:
        with self._lock:
            self._counts.clear()
            self._sums.clear()
            self._bucket_counts.clear()
            self._samples.clear()


class MetricsRegistry:
    """
    Central, thread-safe metrics registry exposing all production RAG metrics.
    """
    def __init__(self):
        self._counters: Dict[str, Counter] = {}
        self._gauges: Dict[str, Gauge] = {}
        self._histograms: Dict[str, Histogram] = {}
        self._lock = threading.Lock()
        self._init_standard_metrics()

    def _init_standard_metrics(self) -> None:
        # Traffic & Execution
        self.register_counter("rag_requests_total", "Total requests received across endpoints")
        self.register_gauge("rag_concurrent_requests", "Current active concurrent requests")
        self.register_gauge("rag_queue_depth", "Current queue depth of pending requests")
        self.register_histogram("rag_request_duration_seconds", "Total end-to-end request duration in seconds")
        self.register_histogram("rag_phase_latency_seconds", "Per-phase latency in seconds")

        # Errors, Retries & Fallbacks
        self.register_counter("rag_errors_total", "Total errors categorized by phase and type")
        self.register_counter("rag_retries_total", "Total retried operations")
        self.register_counter("rag_timeouts_total", "Total timeout events")
        self.register_counter("rag_fallback_total", "Total retrieval fallback events")

        # Grounding, Quality & Citations
        self.register_counter("rag_citation_failures_total", "Total citation verification failures")
        self.register_counter("rag_validation_failures_total", "Total response validation failures")

        # Cache & Ingestion
        self.register_counter("rag_cache_events_total", "Pre-retrieval semantic cache events (hit, miss, bypass)")
        self.register_counter("rag_ingestion_failures_total", "Total offline document ingestion failures")

        # Health & Tenant Security
        self.register_gauge("rag_database_healthy", "1 if PostgreSQL/pgvector is healthy, 0 otherwise")
        self.register_gauge("rag_model_service_healthy", "1 if external LLM provider is healthy, 0 otherwise")
        self.register_counter("rag_tenant_denied_total", "Total cross-tenant or unauthorized access rejections")
        self.register_counter("rag_token_usage_total", "Estimated LLM tokens used by tenant and model")

        # Initial gauge states
        self.get_gauge("rag_database_healthy").set(1.0)
        self.get_gauge("rag_model_service_healthy").set(1.0)

    def register_counter(self, name: str, help_text: str) -> Counter:
        with self._lock:
            if name not in self._counters:
                self._counters[name] = Counter(name, help_text)
            return self._counters[name]

    def register_gauge(self, name: str, help_text: str) -> Gauge:
        with self._lock:
            if name not in self._gauges:
                self._gauges[name] = Gauge(name, help_text)
            return self._gauges[name]

    def register_histogram(
        self, name: str, help_text: str, buckets: Tuple[float, ...] = DEFAULT_BUCKETS
    ) -> Histogram:
        with self._lock:
            if name not in self._histograms:
                self._histograms[name] = Histogram(name, help_text, buckets)
            return self._histograms[name]

    def get_counter(self, name: str) -> Counter:
        return self._counters[name]

    def get_gauge(self, name: str) -> Gauge:
        return self._gauges[name]

    def get_histogram(self, name: str) -> Histogram:
        return self._histograms[name]

    def reset_all(self) -> None:
        """Resets all metrics for testing."""
        with self._lock:
            for c in self._counters.values():
                c.reset()
            for g in self._gauges.values():
                g.reset()
            for h in self._histograms.values():
                h.reset()
            self._gauges["rag_database_healthy"].set(1.0)
            self._gauges["rag_model_service_healthy"].set(1.0)

    def generate_prometheus_exposition(self) -> str:
        """
        Renders complete Prometheus text exposition format (Version 0.0.4).
        """
        lines: List[str] = []

        # 1. Counters
        for name, counter in sorted(self._counters.items()):
            lines.append(f"# HELP {name} {counter.help_text}")
            lines.append(f"# TYPE {name} counter")
            values = counter.get_all()
            if not values:
                lines.append(f"{name} 0.0")
            else:
                for lbl, val in sorted(values.items()):
                    lines.append(f"{name}{lbl} {val}")

        # 2. Gauges
        for name, gauge in sorted(self._gauges.items()):
            lines.append(f"# HELP {name} {gauge.help_text}")
            lines.append(f"# TYPE {name} gauge")
            values = gauge.get_all()
            if not values:
                lines.append(f"{name} 0.0")
            else:
                for lbl, val in sorted(values.items()):
                    lines.append(f"{name}{lbl} {val}")

        # 3. Histograms
        for name, hist in sorted(self._histograms.items()):
            lines.append(f"# HELP {name} {hist.help_text}")
            lines.append(f"# TYPE {name} histogram")
            with hist._lock:
                all_lbls = sorted(list(set(list(hist._counts.keys()) + list(hist._sums.keys()))))
                if not all_lbls:
                    # Empty histogram
                    lines.append(f'{name}_count 0')
                    lines.append(f'{name}_sum 0.0')
                else:
                    for lbl in all_lbls:
                        # Extract inner labels dictionary string
                        inner_lbl = lbl[1:-1] if lbl.startswith("{") and lbl.endswith("}") else ""
                        prefix = f"{inner_lbl}," if inner_lbl else ""
                        for b in hist.buckets:
                            b_count = hist._bucket_counts[lbl].get(b, 0)
                            lines.append(f'{name}_bucket{{{prefix}le="{b}"}} {b_count}')
                        lines.append(f'{name}_bucket{{{prefix}le="+Inf"}} {hist._counts.get(lbl, 0)}')
                        lines.append(f"{name}_sum{lbl} {round(hist._sums.get(lbl, 0.0), 4)}")
                        lines.append(f"{name}_count{lbl} {hist._counts.get(lbl, 0)}")

        return "\n".join(lines) + "\n"


# Singleton instance
_GLOBAL_METRICS = MetricsRegistry()


def get_metrics_registry() -> MetricsRegistry:
    """Returns the global MetricsRegistry instance."""
    return _GLOBAL_METRICS
