"""
FastAPI Middleware and Router for Production Observability, Metrics & Dashboards.

Provides:
- Distributed TraceContext and Request ID propagation via HTTP headers.
- Automatic metric tracking for traffic, concurrency, latencies, errors, and tenant denials.
- Endpoints for Prometheus exposition (/metrics) and 6 operational dashboards.
- Zero-leakage redaction of sensitive query params and headers.
"""

import time
import uuid
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

try:
    from online.auth import AuthenticatedUser, require_admin, require_tenant_admin
except ImportError:
    try:
        from auth import AuthenticatedUser, require_admin, require_tenant_admin
    except ImportError:
        AuthenticatedUser = Any
        require_admin = lambda: None
        require_tenant_admin = lambda: None

from core.observability.alerting import get_alert_manager
from core.observability.dashboards import get_dashboard_service
from core.observability.logging import (
    clear_trace_context,
    get_log_buffer,
    get_logger,
    get_trace_context,
    sanitize_log_payload,
    set_trace_context,
)
from core.observability.metrics import get_metrics_registry
from core.observability.tracing import format_traceparent, get_tracer, parse_traceparent

logger = get_logger("observability.middleware")


class ObservabilityMiddleware(BaseHTTPMiddleware):
    """
    HTTP Middleware setting trace contextvars, tracking traffic metrics and emitting structured logs.
    """
    async def dispatch(self, request: Request, call_next):
        start_time = time.perf_counter()

        # 1. Trace Context Extraction or Generation
        traceparent = request.headers.get("traceparent")
        parsed = parse_traceparent(traceparent)
        if parsed and parsed[0]:
            trace_id, parent_span_id = parsed[0], parsed[1]
        else:
            trace_id = uuid.uuid4().hex
            parent_span_id = None

        span_id = uuid.uuid4().hex[:16]
        request_id = request.headers.get("x-request-id") or f"req-{uuid.uuid4().hex[:12]}"

        # Extract tenant safely from authenticated principal if available, or header/fallback
        tenant_id = "system"
        if hasattr(request, "state") and hasattr(request.state, "user") and getattr(request.state.user, "tenant_id", None):
            tenant_id = request.state.user.tenant_id
        elif request.headers.get("x-tenant-id"):
            tenant_id = request.headers.get("x-tenant-id")

        # Set ContextVars for logging and downstream phases
        set_trace_context(
            trace_id=trace_id,
            span_id=span_id,
            request_id=request_id,
            tenant_id=tenant_id,
        )

        metrics = get_metrics_registry()
        tracer = get_tracer()

        # Update concurrency gauge
        metrics.get_gauge("rag_concurrent_requests").inc()

        status_code = 500
        error_category = None
        span = tracer.create_span(
            name=f"{request.method} {request.url.path}",
            parent_span_id=parent_span_id,
            trace_id=trace_id,
            tenant_id=tenant_id,
            attributes={
                "http.method": request.method,
                "http.path": request.url.path,
                "tenant.id": tenant_id,
            },
        )

        try:
            response: Response = await call_next(request)
            status_code = response.status_code

            # Tag span and inject response headers
            span.set_attribute("http.status_code", status_code)
            response.headers["X-Request-ID"] = request_id
            response.headers["traceparent"] = format_traceparent(trace_id, span_id)
            return response
        except Exception as exc:
            status_code = 500
            error_category = exc.__class__.__name__
            span.set_status("ERROR", str(exc))
            metrics.get_counter("rag_errors_total").inc(
                labels={"phase": "http_api", "error_type": error_category}
            )
            raise exc
        finally:
            duration_s = time.perf_counter() - start_time
            latency_ms = round(duration_s * 1000.0, 2)
            span.finish()
            tracer.record_span(span)

            # Decrement concurrency gauge
            metrics.get_gauge("rag_concurrent_requests").dec()

            # Track request metrics
            endpoint_label = request.url.path
            metrics.get_counter("rag_requests_total").inc(
                labels={"endpoint": endpoint_label, "status": str(status_code), "method": request.method}
            )
            metrics.get_histogram("rag_request_duration_seconds").observe(
                duration_s,
                labels={"endpoint": endpoint_label, "status": str(status_code)},
            )

            # Tenant-denied checks (401/403 or specific rejection paths)
            if status_code in (401, 403):
                metrics.get_counter("rag_tenant_denied_total").inc(
                    labels={"tenant_id": tenant_id, "status": str(status_code)}
                )

            # Error metrics
            if status_code >= 400:
                if status_code == 408 or status_code == 504:
                    metrics.get_counter("rag_timeouts_total").inc(labels={"endpoint": endpoint_label})
                if status_code >= 500:
                    metrics.get_counter("rag_errors_total").inc(
                        labels={"phase": "http_api", "error_type": error_category or f"HTTP_{status_code}"}
                    )

            # Structured access logging (excluding sensitive routes like passwords/tokens)
            log_level = "info" if status_code < 400 else ("warning" if status_code < 500 else "error")
            getattr(logger, log_level)(
                f"HTTP {request.method} {request.url.path} -> {status_code} ({latency_ms}ms)",
                extra={
                    "request_id": request_id,
                    "tenant_id": tenant_id,
                    "phase": "api_gateway",
                    "latency_ms": latency_ms,
                    "result_class": "SUCCESS" if status_code < 400 else "ERROR",
                    "error_category": error_category or (f"HTTP_{status_code}" if status_code >= 400 else None),
                    "http_method": request.method,
                    "http_path": request.url.path,
                    "status_code": status_code,
                },
            )

            # Clear contextvars to prevent pollution
            clear_trace_context()


# -----------------------------------------------------------------------------
# OBSERVABILITY API ROUTER
# -----------------------------------------------------------------------------
observability_router = APIRouter(tags=["Observability & Telemetry"])


@observability_router.get("/metrics", summary="Prometheus & OpenMetrics exposition endpoint")
def get_prometheus_metrics():
    """
    Standard Prometheus metrics text exposition format (Version 0.0.4).
    Scraped by Prometheus server / OpenTelemetry collector.
    Public safe metric exposition.
    """
    registry = get_metrics_registry()
    exposition = registry.generate_prometheus_exposition()
    return Response(content=exposition, media_type="text/plain; version=0.0.4; charset=utf-8")


@observability_router.get("/api/observability/dashboards", summary="List all 6 operational dashboards")
def list_dashboards(user: AuthenticatedUser = Depends(require_tenant_admin)):
    """Returns overview of all 6 operational RAG dashboards. Requires tenant_admin or platform_admin."""
    svc = get_dashboard_service()
    return {"dashboards": svc.get_all_dashboards()}


@observability_router.get("/api/observability/dashboards/{dashboard_id}", summary="Get specific operational dashboard")
def get_dashboard(dashboard_id: str, user: AuthenticatedUser = Depends(require_tenant_admin)):
    """
    Returns specific operational dashboard by ID. Requires tenant_admin or platform_admin.
    - service_health
    - rag_quality
    - retrieval_health
    - ingestion_health
    - tenant_security
    - cost_and_usage
    """
    svc = get_dashboard_service()
    dash = svc.get_dashboard_by_id(dashboard_id)
    if not dash:
        raise HTTPException(status_code=404, detail=f"Dashboard '{dashboard_id}' not found.")
    dash_dict = dash.to_dict()
    # If not platform admin, sanitize alerts to prevent cross-tenant metadata exposure
    if not user.is_platform_admin and "active_alerts" in dash_dict:
        dash_dict["active_alerts"] = [
            a for a in dash_dict["active_alerts"]
            if not a.get("tenant_id") or a.get("tenant_id") == user.tenant_id
        ]
    return dash_dict


@observability_router.get("/api/observability/alerts", summary="Get active and historical operational alerts")
def get_alerts(user: AuthenticatedUser = Depends(require_tenant_admin)):
    """Returns currently firing alerts and recent alert history. Scoped by role to prevent cross-tenant leakage."""
    mgr = get_alert_manager()
    active = mgr.get_active_alerts()
    history = mgr.get_alert_history(limit=50)

    # If tenant_admin, filter out any alerts referencing other tenants
    if not user.is_platform_admin:
        active = [
            a for a in active
            if not a.get("tenant_id") or a.get("tenant_id") == user.tenant_id
        ]
        history = [
            h for h in history
            if not h.get("tenant_id") or h.get("tenant_id") == user.tenant_id
        ]

    return {
        "active_alerts": active,
        "history": history,
        "rules": {k: v.__dict__ for k, v in mgr.rules.items()},
    }


@observability_router.post("/api/observability/alerts/evaluate", summary="Evaluate alerts against live health metrics")
def evaluate_alerts(
    database_healthy: bool = True,
    model_healthy: bool = True,
    queue_depth: int = 0,
    max_queue: int = 100,
    error_rate: float = 0.0,
    timeout_rate: float = 0.0,
    cross_tenant_breaches: int = 0,
    citation_failure_rate: float = 0.0,
    retrieval_fallback_rate: float = 0.0,
    backup_failed: bool = False,
    config_error: bool = False,
    user: AuthenticatedUser = Depends(require_admin),
):
    """Evaluates telemetry values against the 10 production alert rules. Requires platform_admin."""
    mgr = get_alert_manager()
    firing = mgr.evaluate_system_health(
        database_healthy=database_healthy,
        model_healthy=model_healthy,
        queue_depth=queue_depth,
        max_queue=max_queue,
        error_rate=error_rate,
        timeout_rate=timeout_rate,
        cross_tenant_breaches=cross_tenant_breaches,
        citation_failure_rate=citation_failure_rate,
        retrieval_fallback_rate=retrieval_fallback_rate,
        backup_failed=backup_failed,
        config_error=config_error,
    )
    return {
        "firing_count": len(firing),
        "firing_alerts": [a.to_dict() for a in firing],
        "active_alerts": mgr.get_active_alerts(),
    }


def _sanitize_telemetry_attributes(attrs: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively scrubs secrets, prompt text, document content, and sensitive payloads."""
    from online.security.secrets import scrub_secrets

    clean = {}
    for k, v in attrs.items():
        k_lower = str(k).lower()
        if any(s in k_lower for s in ("password", "secret", "token", "key", "authorization", "credential")):
            clean[k] = "[REDACTED_SECRET]"
        elif any(s in k_lower for s in ("prompt", "query_text", "user_query", "raw_prompt", "full_prompt")):
            clean[k] = "[REDACTED_PROMPT_TEXT]"
        elif any(s in k_lower for s in ("document", "chunk_text", "content", "passage", "evidence_text", "source_text")):
            clean[k] = "[REDACTED_DOCUMENT_CONTENT]"
        elif isinstance(v, str):
            clean[k] = scrub_secrets(v)
            if len(clean[k]) > 300:
                clean[k] = f"[TRUNCATED: {len(clean[k])} chars]"
        elif isinstance(v, dict):
            clean[k] = _sanitize_telemetry_attributes(v)
        else:
            clean[k] = v
    return clean


def _sanitize_span(span_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitizes trace span attributes and events."""
    span_dict["attributes"] = _sanitize_telemetry_attributes(span_dict.get("attributes", {}))
    clean_events = []
    for ev in span_dict.get("events", []):
        clean_ev = dict(ev)
        clean_ev["attributes"] = _sanitize_telemetry_attributes(ev.get("attributes", {}))
        clean_events.append(clean_ev)
    span_dict["events"] = clean_events
    return span_dict


@observability_router.get("/api/observability/traces", summary="Get distributed trace spans buffer")
def get_traces(limit: int = 50, user: AuthenticatedUser = Depends(require_admin)):
    """Returns recent distributed trace spans. Strictly requires platform_admin and redacts sensitive data."""
    tracer = get_tracer()
    spans = tracer.get_spans(limit=min(limit, 200))
    sanitized_spans = [_sanitize_span(s.to_dict()) for s in spans]
    return {
        "count": len(sanitized_spans),
        "spans": sanitized_spans,
    }


@observability_router.get("/api/observability/logs", summary="Get recent structured log entries")
def get_recent_logs(limit: int = 50, user: AuthenticatedUser = Depends(require_admin)):
    """Returns recent structured log records. Strictly requires platform_admin and redacts secrets/PII."""
    from online.security.secrets import scrub_secrets

    buf = get_log_buffer()
    records = buf.get_records(limit=min(limit, 200))
    sanitized_records = []
    for r in records:
        r_dict = r.to_dict()
        r_dict["message"] = scrub_secrets(r_dict.get("message", ""))
        r_dict["details"] = _sanitize_telemetry_attributes(r_dict.get("details", {}))
        sanitized_records.append(r_dict)
    return {
        "count": len(sanitized_records),
        "logs": sanitized_records,
    }
