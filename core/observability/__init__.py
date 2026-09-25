"""
Core Observability, Monitoring, Distributed Tracing, Alerting & Dashboards Package.

Provides unified telemetry for enterprise RAG platforms:
- Structured JSON logging with contextvars & zero-leakage redaction.
- Prometheus & OpenMetrics compatible metrics registry.
- Distributed tracing with W3C TraceContext propagation.
- Actionable operational alerting with strict ownership & runbooks.
- Real-time diagnostic and audit dashboards.
"""

from core.observability.alerting import (
    AlertInstance,
    AlertManager,
    AlertRule,
    AlertSeverity,
    AlertStatus,
    STANDARD_ALERT_RULES,
    get_alert_manager,
)
from core.observability.dashboards import (
    DashboardService,
    DashboardWidget,
    OperationalDashboard,
    get_dashboard_service,
)
from core.observability.logging import (
    StructuredJsonFormatter,
    StructuredLogRecord,
    clear_trace_context,
    get_log_buffer,
    get_logger,
    get_trace_context,
    redact_sensitive_text,
    sanitize_log_payload,
    set_trace_context,
)
from core.observability.metrics import (
    Counter,
    Gauge,
    Histogram,
    MetricsRegistry,
    get_metrics_registry,
)
from core.observability.middleware import (
    ObservabilityMiddleware,
    observability_router,
)
from core.observability.tracing import (
    Span,
    TraceBuffer,
    Tracer,
    format_traceparent,
    get_tracer,
    parse_traceparent,
)

__all__ = [
    # Middleware & Router
    "ObservabilityMiddleware",
    "observability_router",
    # Logging
    "StructuredJsonFormatter",
    "StructuredLogRecord",
    "clear_trace_context",
    "get_log_buffer",
    "get_logger",
    "get_trace_context",
    "redact_sensitive_text",
    "sanitize_log_payload",
    "set_trace_context",
    # Metrics
    "Counter",
    "Gauge",
    "Histogram",
    "MetricsRegistry",
    "get_metrics_registry",
    # Tracing
    "Span",
    "TraceBuffer",
    "Tracer",
    "format_traceparent",
    "get_tracer",
    "parse_traceparent",
    # Alerting
    "AlertInstance",
    "AlertManager",
    "AlertRule",
    "AlertSeverity",
    "AlertStatus",
    "STANDARD_ALERT_RULES",
    "get_alert_manager",
    # Dashboards
    "DashboardService",
    "DashboardWidget",
    "OperationalDashboard",
    "get_dashboard_service",
]
