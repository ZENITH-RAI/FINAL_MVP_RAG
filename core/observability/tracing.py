"""
W3C TraceContext-Compliant Distributed Tracing Engine for RAG Pipeline.

Correlates:
- HTTP API requests
- Offline ingestion phases (Phase 1 to 6.5)
- Online query phases (Phase 7, 8, 8.1-8.3, 9, 10, Evaluation)
- Downstream database and model calls
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import os
import re
import secrets
import threading
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

# Active Span Context Variable
_CURRENT_SPAN: ContextVar[Optional["Span"]] = ContextVar("current_span", default=None)


def generate_trace_id() -> str:
    """Generates a random 32-hex-character W3C trace ID."""
    return secrets.token_hex(16)


def generate_span_id() -> str:
    """Generates a random 16-hex-character W3C span ID."""
    return secrets.token_hex(8)


def parse_traceparent(header_val: Optional[str]) -> Tuple[Optional[str], Optional[str], str]:
    """
    Parses a W3C traceparent header: '00-<trace_id>-<parent_id>-<flags>'.
    Returns (trace_id, parent_id, flags) or (None, None, '01') if invalid.
    """
    if not header_val or not isinstance(header_val, str):
        return None, None, "01"

    parts = header_val.strip().split("-")
    if len(parts) == 4 and parts[0] == "00":
        trace_id = parts[1]
        parent_id = parts[2]
        flags = parts[3]
        if re.match(r"^[0-9a-f]{32}$", trace_id) and re.match(r"^[0-9a-f]{16}$", parent_id):
            return trace_id, parent_id, flags
    return None, None, "01"


def format_traceparent(trace_id: str, span_id: str, flags: str = "01") -> str:
    """Formats trace_id and span_id as standard W3C traceparent header."""
    return f"00-{trace_id}-{span_id}-{flags}"


@dataclass
class Span:
    """Individual unit of work in distributed trace."""
    name: str
    trace_id: str
    span_id: str
    parent_span_id: Optional[str] = None
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    duration_ms: float = 0.0
    status: str = "OK"  # "OK", "ERROR"
    phase: Optional[str] = None
    tenant_id: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)

    def set_status(self, status: str, error_message: Optional[str] = None) -> None:
        self.status = status
        if error_message:
            self.attributes["error.message"] = str(error_message)

    def finish(self, status: Optional[str] = None, error_message: Optional[str] = None) -> None:
        self.end_time = time.time()
        self.duration_ms = round((self.end_time - self.start_time) * 1000.0, 2)
        if status is not None:
            self.status = status
        if error_message:
            self.status = "ERROR"
            self.attributes["error.message"] = str(error_message)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: Optional[Dict[str, Any]] = None) -> None:
        self.events.append({
            "name": name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "attributes": attributes or {},
        })

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TraceBuffer:
    """Thread-safe bounded in-memory buffer for traces."""
    def __init__(self, max_traces: int = 500):
        self.max_traces = max_traces
        self._traces: Dict[str, List[Span]] = {}
        self._order: List[str] = []
        self._lock = threading.Lock()

    def record_span(self, span: Span) -> None:
        with self._lock:
            if span.trace_id not in self._traces:
                if len(self._order) >= self.max_traces:
                    oldest_id = self._order.pop(0)
                    self._traces.pop(oldest_id, None)
                self._traces[span.trace_id] = []
                self._order.append(span.trace_id)
            self._traces[span.trace_id].append(span)

    def get_trace(self, trace_id: str) -> List[Span]:
        with self._lock:
            return list(self._traces.get(trace_id, []))

    def list_recent_traces(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            recent_ids = list(reversed(self._order[-limit:]))
            result = []
            for t_id in recent_ids:
                spans = self._traces.get(t_id, [])
                if spans:
                    root = spans[0]
                    total_dur = max(s.duration_ms for s in spans) if spans else 0.0
                    has_err = any(s.status == "ERROR" for s in spans)
                    result.append({
                        "trace_id": t_id,
                        "root_span_name": root.name,
                        "tenant_id": root.tenant_id,
                        "span_count": len(spans),
                        "duration_ms": total_dur,
                        "status": "ERROR" if has_err else "OK",
                        "start_time": root.start_time,
                    })
            return result

    def clear(self) -> None:
        with self._lock:
            self._traces.clear()
            self._order.clear()


_GLOBAL_BUFFER = TraceBuffer()


class Tracer:
    """Distributed tracing manager."""
    def __init__(self, buffer: TraceBuffer = _GLOBAL_BUFFER):
        self.buffer = buffer

    def create_span(
        self,
        name: str,
        phase: Optional[str] = None,
        tenant_id: Optional[str] = None,
        attributes: Optional[Dict[str, Any]] = None,
        traceparent: Optional[str] = None,
        parent_span_id: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> Span:
        parent = _CURRENT_SPAN.get()
        if trace_id:
            tid = trace_id
            pid = parent_span_id or (parent.span_id if parent else None)
        elif parent:
            tid = parent.trace_id
            pid = parent_span_id or parent.span_id
        elif traceparent:
            parsed_t, parsed_p, _ = parse_traceparent(traceparent)
            tid = parsed_t or generate_trace_id()
            pid = parent_span_id or parsed_p
        else:
            tid = generate_trace_id()
            pid = parent_span_id

        span = Span(
            name=name,
            trace_id=tid,
            span_id=generate_span_id(),
            parent_span_id=pid,
            phase=phase,
            tenant_id=tenant_id or (parent.tenant_id if parent else None),
            attributes=attributes or {},
        )
        return span

    def record_span(self, span: Span) -> None:
        self.buffer.record_span(span)

    @contextmanager
    def start_span(
        self,
        name: str,
        phase: Optional[str] = None,
        tenant_id: Optional[str] = None,
        attributes: Optional[Dict[str, Any]] = None,
        traceparent: Optional[str] = None,
        parent_span_id: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> Generator[Span, None, None]:
        span = self.create_span(
            name=name,
            phase=phase,
            tenant_id=tenant_id,
            attributes=attributes,
            traceparent=traceparent,
            parent_span_id=parent_span_id,
            trace_id=trace_id,
        )
        token = _CURRENT_SPAN.set(span)
        try:
            yield span
            if span.end_time is None:
                span.finish(status="OK")
        except Exception as ex:
            if span.end_time is None:
                span.finish(status="ERROR", error_message=str(ex))
            raise
        finally:
            _CURRENT_SPAN.reset(token)
            self.buffer.record_span(span)

    def get_spans(self, limit: int = 50) -> List[Span]:
        all_spans = []
        with self.buffer._lock:
            for spans in self.buffer._traces.values():
                all_spans.extend(spans)
        return all_spans[-limit:]

    def clear(self) -> None:
        self.buffer.clear()


_GLOBAL_TRACER = Tracer()


def get_tracer() -> Tracer:
    """Returns the global Tracer instance."""
    return _GLOBAL_TRACER


def get_current_span() -> Optional[Span]:
    """Returns the currently active span in the executing context."""
    return _CURRENT_SPAN.get()


def get_trace_buffer() -> TraceBuffer:
    """Returns the global TraceBuffer instance."""
    return _GLOBAL_BUFFER
