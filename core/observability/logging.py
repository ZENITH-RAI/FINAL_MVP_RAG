"""
Enterprise Structured JSON Logging Engine with Zero-Leakage Safeguards.

Guarantees:
- Contextual logging with request_id, ingestion_run_id, user_id, tenant_id, doc_id, version_id,
  phase, latency_ms, result_class, and error_category.
- Automatic context propagation via Python contextvars across async tasks.
- Zero-leakage policy: recursively scrubs credentials, API keys, passwords, JWTs,
  full private document texts, and sensitive prompt injections.
"""

from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

from online.security.secrets import scrub_secrets

# Bounded in-memory buffer for automated verification and test inspection
_LOG_BUFFER: List[Dict[str, Any]] = []
_MAX_BUFFER_SIZE = 2000

# Context variables for automatic context propagation
_TRACE_CONTEXT: ContextVar[Dict[str, Any]] = ContextVar("trace_context", default={})


def set_trace_context(
    request_id: Optional[str] = None,
    ingestion_run_id: Optional[str] = None,
    user_id: Optional[str] = None,
    principal_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
    doc_id: Optional[str] = None,
    version_id: Optional[str] = None,
    trace_id: Optional[str] = None,
    span_id: Optional[str] = None,
    phase: Optional[str] = None,
) -> None:
    """Updates the thread/task-local trace context with contextual identifiers."""
    current = dict(_TRACE_CONTEXT.get() or {})
    if request_id is not None:
        current["request_id"] = request_id
    if ingestion_run_id is not None:
        current["ingestion_run_id"] = ingestion_run_id
    if user_id is not None:
        current["user_id"] = user_id
    elif principal_id is not None:
        current["user_id"] = principal_id
    if tenant_id is not None:
        current["tenant_id"] = tenant_id
    if doc_id is not None:
        current["doc_id"] = doc_id
    if version_id is not None:
        current["version_id"] = version_id
    if trace_id is not None:
        current["trace_id"] = trace_id
    if span_id is not None:
        current["span_id"] = span_id
    if phase is not None:
        current["phase"] = phase
    _TRACE_CONTEXT.set(current)


def get_trace_context() -> Dict[str, Any]:
    """Returns the current trace context dictionary."""
    return dict(_TRACE_CONTEXT.get() or {})


def clear_trace_context() -> None:
    """Clears the current trace context."""
    _TRACE_CONTEXT.set({})


_EXTRA_PATTERNS = [
    (re.compile(r"sk-[a-zA-Z0-9_\-]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"(password=)[^\s,;]+", re.IGNORECASE), r"\1[REDACTED_PASSWORD]"),
    (re.compile(r"Bearer\s+[a-zA-Z0-9_\-\.]{10,}", re.IGNORECASE), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"AIzaSy[0-9A-Za-z\-_]{10,}"), "AIzaSy[REDACTED_KEY]"),
]


def redact_sensitive_text(text: str, max_length: int = 500) -> str:
    """
    Redacts secrets, masks private documents, and bounds string lengths.
    Never logs raw full document texts or sensitive injection payloads.
    """
    if not isinstance(text, str):
        return text

    # First scrub standard secrets
    scrubbed = scrub_secrets(text)
    scrubbed = scrubbed.replace("***TOKEN_REDACTED***", "[REDACTED_TOKEN]").replace("***REDACTED***", "[REDACTED_SECRET]")
    for pat, rep in _EXTRA_PATTERNS:
        scrubbed = pat.sub(rep, scrubbed)

    # Redact full private documents if raw content exceeds max_length
    if len(scrubbed) > max_length:
        return f"[REDACTED_TEXT: length={len(text)} chars]"
    return scrubbed


def sanitize_log_payload(payload: Any, max_length: int = 300) -> Any:
    """
    Recursively scrubs secrets and redacts private texts across dictionaries, lists, and values.
    """
    if isinstance(payload, dict):
        sanitized = {}
        for k, v in payload.items():
            k_lower = str(k).lower()
            if any(s in k_lower for s in ("password", "secret", "token", "api_key", "authorization", "credential")):
                sanitized[k] = "[REDACTED_SECRET]"
            elif isinstance(v, str) and len(v) > max_length:
                sanitized[k] = f"[REDACTED_TEXT: length={len(v)} chars]"
            else:
                sanitized[k] = sanitize_log_payload(v, max_length)
        return sanitized
    elif isinstance(payload, list):
        return [sanitize_log_payload(item, max_length) for item in payload]
    elif isinstance(payload, str):
        return redact_sensitive_text(payload, max_length)
    return payload


@dataclass
class StructuredLogRecord:
    """Standardized schema for structured observability log records."""
    timestamp: str
    level: str
    logger: str
    message: str
    request_id: Optional[str] = None
    ingestion_run_id: Optional[str] = None
    user_id: Optional[str] = None
    tenant_id: Optional[str] = None
    doc_id: Optional[str] = None
    version_id: Optional[str] = None
    phase: Optional[str] = None
    latency_ms: Optional[float] = None
    result_class: Optional[str] = None
    error_category: Optional[str] = None
    trace_id: Optional[str] = None
    span_id: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        # Drop None fields to keep JSON concise
        return {k: v for k, v in data.items() if v is not None}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str)


class StructuredJsonFormatter(logging.Formatter):
    """
    Logging formatter that renders structured JSON strings incorporating
    contextvars, secret redaction, and standard observability fields.
    """
    def format(self, record: logging.LogRecord) -> str:
        ctx = get_trace_context()
        now_iso = datetime.now(timezone.utc).isoformat()

        # Extract structured extras if passed via extra={}
        details = getattr(record, "details", {})
        if not isinstance(details, dict):
            details = {"raw_details": details}

        details = sanitize_log_payload(details)
        msg_clean = redact_sensitive_text(record.getMessage())

        # Merge contextvars with record attributes
        log_obj = StructuredLogRecord(
            timestamp=now_iso,
            level=record.levelname,
            logger=record.name,
            message=msg_clean,
            request_id=getattr(record, "request_id", ctx.get("request_id")),
            ingestion_run_id=getattr(record, "ingestion_run_id", ctx.get("ingestion_run_id")),
            user_id=getattr(record, "user_id", ctx.get("user_id")),
            tenant_id=getattr(record, "tenant_id", ctx.get("tenant_id")),
            doc_id=getattr(record, "doc_id", ctx.get("doc_id")),
            version_id=getattr(record, "version_id", ctx.get("version_id")),
            phase=getattr(record, "phase", ctx.get("phase")),
            latency_ms=getattr(record, "latency_ms", None),
            result_class=getattr(record, "result_class", None),
            error_category=getattr(record, "error_category", None),
            trace_id=getattr(record, "trace_id", ctx.get("trace_id")),
            span_id=getattr(record, "span_id", ctx.get("span_id")),
            details=details,
        )

        log_dict = log_obj.to_dict()

        # Buffer record in-memory for testing/inspection
        global _LOG_BUFFER
        if len(_LOG_BUFFER) >= _MAX_BUFFER_SIZE:
            _LOG_BUFFER.pop(0)
        _LOG_BUFFER.append(log_dict)

        return json.dumps(log_dict, default=str)


def get_recent_logs(limit: int = 100) -> List[Dict[str, Any]]:
    """Returns the most recent structured log records from the in-memory buffer."""
    return list(_LOG_BUFFER[-limit:])


def clear_log_buffer() -> None:
    """Clears the in-memory structured log buffer."""
    global _LOG_BUFFER
    _LOG_BUFFER.clear()


class LogBuffer:
    """Helper wrapper for accessing the in-memory log buffer."""
    def get_records(self, limit: int = 100) -> List[Dict[str, Any]]:
        return get_recent_logs(limit)

    def clear(self) -> None:
        clear_log_buffer()


_LOG_BUFFER_INSTANCE = LogBuffer()


def get_log_buffer() -> LogBuffer:
    """Returns singleton LogBuffer wrapper."""
    return _LOG_BUFFER_INSTANCE


def get_logger(name: str) -> logging.Logger:
    """Returns configured logger with structured formatter attached."""
    configure_structured_logging()
    return logging.getLogger(name)


def configure_structured_logging(root_level: int = logging.INFO) -> None:
    """Attaches StructuredJsonFormatter to the root and application loggers."""
    root = logging.getLogger()
    formatter = StructuredJsonFormatter()

    # Avoid duplicate handlers
    has_json_handler = False
    for h in root.handlers:
        if isinstance(h.formatter, StructuredJsonFormatter):
            has_json_handler = True
            break

    if not has_json_handler:
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        root.addHandler(handler)
        root.setLevel(root_level)

