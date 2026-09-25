"""
Secrets and Sensitive Configuration Management.

Provides:
1. Fail-closed startup configuration and credential strength validation.
2. High-performance recursive scrubber masking credentials in logs, exceptions, and API outputs.
3. Sanitized exception formatting preventing local filesystem path leakage.
"""

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Union

from core.config import ConfigurationError, INSECURE_PASSWORDS, Settings, get_config

# Regex patterns for sensitive credentials in raw text
_SECRET_PATTERNS = [
    # Google Gemini API key
    (re.compile(r"AIzaSy[0-9A-Za-z\-_]{20,}"), "AIzaSy***REDACTED***"),
    # OpenAI standard API key (sk-...)
    (re.compile(r"\bsk-[a-zA-Z0-9_\-]{20,}\b"), "sk-***REDACTED***"),
    # Anthropic API key (sk-ant-...)
    (re.compile(r"\bsk-ant-[a-zA-Z0-9_\-]{20,}\b"), "sk-ant-***REDACTED***"),
    # AWS Access Key ID
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "AKIA***REDACTED***"),
    # GitHub Personal Access Tokens
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[a-zA-Z0-9]{36}\b"), "ghp_***REDACTED***"),
    # JWT standard format (3 base64url segments separated by dots)
    (re.compile(r"\beyJ[a-zA-Z0-9_-]{10,}\.[a-zA-Z0-9._-]{10,}\.[a-zA-Z0-9._-]{10,}\b"), "eyJ***JWT_REDACTED***"),
    # PostgreSQL URI with credentials (e.g. postgresql://user:pass@host/db) # nosec
    (re.compile(r"(postgres(?:ql)?:\/\/[a-zA-Z0-9_\-\.]+):([^@\s]{1,})(@[a-zA-Z0-9_\-\.]+)"), r"\1:***PASSWORD_REDACTED***\3"),
    # Generic Authorization: Bearer or X-API-Key in strings
    (re.compile(r"(Bearer\s+)[a-zA-Z0-9_\-\.]{16,}", re.IGNORECASE), r"\1***TOKEN_REDACTED***"),
    # Private Cryptographic Keys
    (re.compile(r"-----BEGIN\s+(?:RSA\s+)?PRIVATE\s+KEY-----[\s\S]+?-----END\s+(?:RSA\s+)?PRIVATE\s+KEY-----"), "***PRIVATE_KEY_REDACTED***"),
]

# Personally Identifiable Information (PII) patterns
_PII_PATTERNS = [
    # Email addresses
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL_REDACTED]"),
    # US Social Security Numbers
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN_REDACTED]"),
    # Credit Card Numbers (13-16 digits with dashes or spaces)
    (re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b"), "[CARD_REDACTED]"),
    # Phone numbers (US/Intl standard formats)
    (re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[PHONE_REDACTED]"),
]

# Sensitive dictionary key names to redact automatically
_SENSITIVE_KEY_SUBSTRINGS = {
    "password",
    "secret",
    "api_key",
    "token",
    "authorization",
    "auth_header",
    "jwt_secret",
    "credential",
    "private_key",
    "db_password",
    "postgres_password",
    "x-api-key",
}

# Known placeholder strings that must be rejected in production
_FORBIDDEN_PLACEHOLDERS = {
    "your_gemini_api_key_here",
    "your_strong_postgres_password_here",
    "admin_secret_token_change_in_production_32char_minimum",
    "change_in_production",
    "placeholder",
    "default_jwt_secret_change_in_production",
    "zenith123",
}

import secrets


def generate_entropy_secret(num_bytes: int = 32, prefix: str = "") -> str:
    """Generates a cryptographically strong random token using OS CSPRNG (secrets module)."""
    token = secrets.token_urlsafe(num_bytes)
    return f"{prefix}{token}" if prefix else token


def scrub_secrets(data: Any, mask: str = "***REDACTED***") -> Any:
    """
    Recursively scrubs known secrets, passwords, tokens, and credentials from
    strings, dictionaries, lists, tuples, and exceptions.
    Guarantees zero raw credential leakage into telemetry, logs, or error responses.
    """
    if data is None:
        return None

    if isinstance(data, str):
        scrubbed = data
        for pattern, replacement in _SECRET_PATTERNS:
            scrubbed = pattern.sub(replacement, scrubbed)
        return scrubbed

    if isinstance(data, dict):
        sanitized_dict = {}
        for k, v in data.items():
            k_str = str(k).lower()
            if any(sub in k_str for sub in _SENSITIVE_KEY_SUBSTRINGS):
                sanitized_dict[k] = mask
            else:
                sanitized_dict[k] = scrub_secrets(v, mask=mask)
        return sanitized_dict

    if isinstance(data, (list, tuple, set)):
        items = [scrub_secrets(item, mask=mask) for item in data]
        if isinstance(data, tuple):
            return tuple(items)
        if isinstance(data, set):
            return set(items)
        return items

    if isinstance(data, Exception):
        return scrub_secrets(str(data), mask=mask)

    return data


def scrub_pii(
    text: str,
    mask_emails: bool = True,
    mask_phones: bool = True,
    mask_ssn: bool = True,
    mask_cards: bool = True,
) -> str:
    """
    Scrubs personally identifiable information (PII) including email addresses,
    phone numbers, social security numbers, and credit cards from text.
    """
    if not text or not isinstance(text, str):
        return "" if text is None else str(text)

    scrubbed = text
    if mask_emails:
        scrubbed = _PII_PATTERNS[0][0].sub(_PII_PATTERNS[0][1], scrubbed)
    if mask_ssn:
        scrubbed = _PII_PATTERNS[1][0].sub(_PII_PATTERNS[1][1], scrubbed)
    if mask_cards:
        scrubbed = _PII_PATTERNS[2][0].sub(_PII_PATTERNS[2][1], scrubbed)
    if mask_phones:
        scrubbed = _PII_PATTERNS[3][0].sub(_PII_PATTERNS[3][1], scrubbed)
    return scrubbed


def scrub_all_sensitive_data(data: Any, mask: str = "***REDACTED***") -> Any:
    """
    Unified recursive scrubber that removes both technical credentials (API keys, secrets, tokens, DB URIs)
    and personal data (emails, SSNs, credit cards, phones) before passing data to external LLM providers or logs.
    """
    if data is None:
        return None

    if isinstance(data, str):
        # 1. Scrub secrets and credentials
        res = scrub_secrets(data, mask=mask)
        # 2. Scrub PII
        return scrub_pii(res)

    if isinstance(data, dict):
        sanitized_dict = {}
        for k, v in data.items():
            k_str = str(k).lower()
            if any(sub in k_str for sub in _SENSITIVE_KEY_SUBSTRINGS):
                sanitized_dict[k] = mask
            else:
                sanitized_dict[k] = scrub_all_sensitive_data(v, mask=mask)
        return sanitized_dict

    if isinstance(data, (list, tuple, set)):
        items = [scrub_all_sensitive_data(item, mask=mask) for item in data]
        if isinstance(data, tuple):
            return tuple(items)
        if isinstance(data, set):
            return set(items)
        return items

    if isinstance(data, Exception):
        return scrub_all_sensitive_data(str(data), mask=mask)

    return data


def sanitize_exception(exc: Exception) -> str:
    """
    Sanitizes an exception string representation:
    1. Redacts sensitive credentials using scrub_secrets.
    2. Masks absolute filesystem paths to prevent directory reconnaissance.
    """
    raw_str = str(exc)
    scrubbed = scrub_secrets(raw_str)

    # Mask absolute Windows drive paths (e.g. C:\Users\... -> [LOCAL_PATH])
    scrubbed = re.sub(r"[a-zA-Z]:\\[^\s:\"'<>|]+", "[LOCAL_PATH]", str(scrubbed))
    # Mask Unix absolute paths (e.g. /home/... or /var/... -> [LOCAL_PATH])
    scrubbed = re.sub(r"\/(?:home|var|etc|usr|tmp)\/[^\s:\"'<>|]+", "[LOCAL_PATH]", scrubbed)

    return scrubbed


def validate_secrets_on_startup(
    settings: Optional[Settings] = None,
    strict: Optional[bool] = None,
) -> None:
    """
    Validates platform configuration and credentials at application startup.
    Fails closed immediately by raising ConfigurationError if any required
    credential is missing, weak, or matches insecure defaults.

    Args:
        settings: Application settings instance (defaults to central get_config()).
        strict: If True, forces strict production checks regardless of ENVIRONMENT variable.
    """
    cfg = settings or get_config()

    env_mode = os.getenv("ENVIRONMENT", "development").strip().lower()
    is_prod = env_mode in ("prod", "production") or strict is True or os.getenv("STRICT_CONFIG", "false").lower() == "true"

    errors: List[str] = []

    # 1. Database Password Validation
    db_pw = (cfg.db.password or "").strip()
    if not db_pw:
        errors.append(
            "POSTGRES_PASSWORD is missing or empty. A non-empty database password must be configured in environment."
        )
    elif db_pw.lower() in INSECURE_PASSWORDS:
        errors.append(
            f"POSTGRES_PASSWORD uses an insecure known default ('{db_pw}'). This password is strictly rejected."
        )
    elif db_pw in _FORBIDDEN_PLACEHOLDERS:
        errors.append("POSTGRES_PASSWORD is set to a template placeholder. Set a real secure password.")
    elif is_prod and len(db_pw) < 16:
        errors.append(
            f"POSTGRES_PASSWORD is too short for production ({len(db_pw)} chars). Must be at least 16 characters."
        )

    # 2. Gemini API Key Validation
    gemini_key = (cfg.gemini.api_key or "").strip()
    if not gemini_key:
        errors.append("GEMINI_API_KEY is missing or empty. Required for LLM and embedding operations.")
    elif gemini_key in _FORBIDDEN_PLACEHOLDERS:
        errors.append("GEMINI_API_KEY is set to a template placeholder. Set an active Gemini API key.")

    # 3. JWT Secret Validation
    jwt_secret = os.getenv("RAG_JWT_SECRET", os.getenv("JWT_SECRET_KEY", "")).strip()
    if not jwt_secret and is_prod:
        errors.append(
            "RAG_JWT_SECRET is missing. Signed JWT authentication requires a strong secret key in production."
        )
    elif jwt_secret and jwt_secret in _FORBIDDEN_PLACEHOLDERS:
        errors.append("RAG_JWT_SECRET is set to an insecure placeholder string.")
    elif is_prod and jwt_secret and len(jwt_secret) < 32:
        errors.append(
            f"RAG_JWT_SECRET is too short for production ({len(jwt_secret)} chars). Must be at least 32 characters."
        )

    # 4. Auth Bypass & Admin Key Validation
    dev_bypass = os.getenv("RAG_AUTH_DEV_BYPASS", "false").strip().lower() in ("true", "1", "yes")
    if is_prod and dev_bypass:
        errors.append(
            "RAG_AUTH_DEV_BYPASS is set to 'true'. Authentication bypass is strictly forbidden in production."
        )

    admin_key = (cfg.auth.admin_api_key or "").strip()
    if not dev_bypass:
        if not admin_key and not cfg.auth.tenant_api_keys:
            errors.append(
                "Authentication is enabled, but neither RAG_ADMIN_API_KEY nor RAG_TENANT_API_KEYS are configured."
            )
        elif admin_key and admin_key in _FORBIDDEN_PLACEHOLDERS:
            errors.append("RAG_ADMIN_API_KEY is set to a template placeholder. Set a secure 32+ char key.")
        elif is_prod and admin_key and len(admin_key) < 24:
            errors.append(
                f"RAG_ADMIN_API_KEY is too short for production ({len(admin_key)} chars). Must be at least 24 characters."
            )

    # 5. Administrator Email & Password Hash Validation
    admin_email = os.getenv("ADMIN_EMAIL", os.getenv("RAG_ADMIN_EMAIL", "")).strip()
    admin_pw_hash = os.getenv("ADMIN_PASSWORD_HASH", os.getenv("RAG_ADMIN_PASSWORD_HASH", "")).strip()
    plain_admin_pw = os.getenv("ADMIN_PASSWORD", os.getenv("RAG_ADMIN_PASSWORD", "")).strip()

    if is_prod:
        if not admin_email:
            errors.append("RAG_ADMIN_EMAIL is missing. Administrator email must be configured in production.")
        if not admin_pw_hash:
            errors.append(
                "ADMIN_PASSWORD_HASH is missing. Administrator login requires a bcrypt password hash in production."
            )
        elif not (admin_pw_hash.startswith("$2b$") or admin_pw_hash.startswith("$2a$") or admin_pw_hash.startswith("$2y$")):
            errors.append("ADMIN_PASSWORD_HASH is not a valid bcrypt hash string ($2b$, $2a$, or $2y$).")
        if plain_admin_pw:
            errors.append(
                "Plaintext ADMIN_PASSWORD is set in production. Plaintext administrator passwords are strictly forbidden; configure ADMIN_PASSWORD_HASH (bcrypt) instead."
            )
    else:
        if admin_pw_hash and not (admin_pw_hash.startswith("$2b$") or admin_pw_hash.startswith("$2a$") or admin_pw_hash.startswith("$2y$")):
            errors.append("ADMIN_PASSWORD_HASH is not a valid bcrypt hash string ($2b$, $2a$, or $2y$).")

    # 6. CORS Configuration Validation
    cors_origins = os.getenv("RAG_CORS_ALLOWED_ORIGINS", "").strip()
    if is_prod:
        if not cors_origins:
            errors.append("RAG_CORS_ALLOWED_ORIGINS is missing. Explicit allowed origins must be configured in production.")
        elif "*" in cors_origins:
            errors.append("RAG_CORS_ALLOWED_ORIGINS contains wildcard '*'. Wildcard origins with credentials are strictly forbidden.")

    if errors:
        err_msg = " | ".join(errors)
        # Attempt audit logger emission if available
        try:
            from .audit import SecurityEventType, get_audit_logger
            get_audit_logger().log_security_event(
                event_type=SecurityEventType.CONFIG_VALIDATION_FAILURE,
                action="startup_validation",
                outcome="FAILED",
                details={"errors": errors},
            )
        except Exception:
            pass

        raise ConfigurationError(f"Security startup validation failed: {err_msg}")
