"""
Enterprise Security Package for Multi-Tenant RAG Platform.

Modules:
- secrets: Fail-closed configuration validation and recursive secret scrubbing.
- audit: Structured security event logging with sanitized payloads.
"""

from .secrets import (
    sanitize_exception,
    scrub_all_sensitive_data,
    scrub_pii,
    scrub_secrets,
    validate_secrets_on_startup,
)
from .audit import SecurityAuditLogger, SecurityEventType, get_audit_logger
from .cors import configure_cors, get_cors_configuration
from .headers import SecurityHeadersMiddleware, configure_security_headers, get_content_security_policy

__all__ = [
    "scrub_secrets",
    "scrub_pii",
    "scrub_all_sensitive_data",
    "sanitize_exception",
    "validate_secrets_on_startup",
    "SecurityAuditLogger",
    "SecurityEventType",
    "get_audit_logger",
    "configure_cors",
    "get_cors_configuration",
    "SecurityHeadersMiddleware",
    "configure_security_headers",
    "get_content_security_policy",
]
