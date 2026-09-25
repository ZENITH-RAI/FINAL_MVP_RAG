"""
Structured Security Audit Logging System.

Records security-relevant events without exposing sensitive queries or raw credentials:
- Authentication failures (missing, malformed, expired, or revoked tokens/keys)
- Access denied events (insufficient role permissions or cross-tenant boundary violations)
- Tenant context changes (administrative tenant assumption)
- Document lifecycle operations (upload, delete, version activation)
- Administrative actions (database purge, global cache invalidation)
- Suspicious retrieval or prompt injection events
- Rate-limit and concurrency threshold violations
- Startup configuration and secret validation failures
"""

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any, Deque, Dict, List, Optional

from .secrets import scrub_secrets

# Dedicated security audit logger
logger = logging.getLogger("security.audit")


class SecurityEventType(str, Enum):
    """Categories of security-relevant audit events."""
    AUTH_FAILURE = "auth_failure"
    ACCESS_DENIED = "access_denied"
    TENANT_CHANGE = "tenant_change"
    DOCUMENT_UPLOAD = "document_upload"
    DOCUMENT_STAGE = "document_stage"
    DOCUMENT_DELETE = "document_delete"
    DOCUMENT_RESTORE = "document_restore"
    DOCUMENT_DEACTIVATE = "document_deactivate"
    DOCUMENT_QUARANTINE = "document_quarantine"
    DOCUMENT_PURGE = "document_purge"
    VERSION_ACTIVATION = "version_activation"
    ADMIN_ACTION = "admin_action"
    INJECTION_DETECTED = "injection_detected"
    RATE_LIMIT_EXCEEDED = "rate_limit_exceeded"
    CONFIG_VALIDATION_FAILURE = "config_validation_failure"



@dataclass
class SecurityAuditEvent:
    """Structured security event record compliant with enterprise audit standards."""
    event_type: SecurityEventType
    action: str
    outcome: str  # "SUCCESS", "DENIED", "FAILED", "QUARANTINED"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    request_id: Optional[str] = None
    principal_id: Optional[str] = None
    tenant_id: Optional[str] = None
    target_tenant_id: Optional[str] = None
    client_ip: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["event_type"] = self.event_type.value
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str)


class SecurityAuditLogger:
    """
    Thread-safe structured audit logger emitting JSON security records.
    Maintains a bounded in-memory buffer for automated test inspection and telemetry.
    """
    def __init__(self, buffer_size: int = 1000) -> None:
        self._lock = threading.Lock()
        self._events: Deque[SecurityAuditEvent] = deque(maxlen=buffer_size)
        self._setup_file_handler()

    def _setup_file_handler(self) -> None:
        """Sets up dedicated audit log file if enabled."""
        log_dir = Path("logs")
        try:
            log_dir.mkdir(exist_ok=True)
            log_file = log_dir / "audit.log"
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(logging.Formatter("%(message)s"))
            logger.addHandler(file_handler)
            logger.setLevel(logging.INFO)
        except Exception:
            # Fallback gracefully if directory is non-writable
            pass

    def log_security_event(
        self,
        event_type: SecurityEventType,
        action: str,
        outcome: str,
        request_id: Optional[str] = None,
        principal_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
        target_tenant_id: Optional[str] = None,
        client_ip: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> SecurityAuditEvent:
        """
        Records a structured security event after scrubbing sensitive secrets.
        Guarantees zero leakage of credentials, passwords, tokens, or raw PII.
        """
        # Strictly scrub details payload
        sanitized_details = scrub_secrets(details or {})

        event = SecurityAuditEvent(
            event_type=event_type,
            action=action,
            outcome=outcome,
            request_id=request_id,
            principal_id=principal_id,
            tenant_id=tenant_id,
            target_tenant_id=target_tenant_id,
            client_ip=client_ip,
            details=sanitized_details,
        )

        with self._lock:
            self._events.append(event)

        # Log formatted JSON string
        logger.info(event.to_json())
        return event

    def get_recent_events(
        self,
        limit: int = 50,
        event_type: Optional[SecurityEventType] = None,
        tenant_id: Optional[str] = None,
    ) -> List[SecurityAuditEvent]:
        """Returns recent events from the in-memory buffer with optional filtering."""
        with self._lock:
            items = list(self._events)

        if event_type:
            items = [e for e in items if e.event_type == event_type]
        if tenant_id:
            items = [e for e in items if e.tenant_id == tenant_id or e.target_tenant_id == tenant_id]

        return items[-limit:]

    def clear(self) -> None:
        """Clears in-memory buffer (primarily for test resets)."""
        with self._lock:
            self._events.clear()


# Global audit logger singleton
_AUDIT_LOGGER_INSTANCE: Optional[SecurityAuditLogger] = None


def get_audit_logger() -> SecurityAuditLogger:
    """Returns the central SecurityAuditLogger singleton."""
    global _AUDIT_LOGGER_INSTANCE
    if _AUDIT_LOGGER_INSTANCE is None:
        _AUDIT_LOGGER_INSTANCE = SecurityAuditLogger()
    return _AUDIT_LOGGER_INSTANCE
