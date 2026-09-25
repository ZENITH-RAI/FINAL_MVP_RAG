"""
Authentication and session management router.
Handles administrator login, profile retrieval, logout, and short-lived SSE stream tokens.
"""

import logging
import os
import secrets
from typing import Tuple

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel

from online.auth import (
    AuthenticatedUser,
    ROLE_PERMISSIONS,
    Role,
    create_access_token,
    create_stream_token,
    decode_access_token,
    extract_credential,
    get_current_user,
    revoke_token,
)

logger = logging.getLogger("web.routers.auth")

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


class AdminLoginRequest(BaseModel):
    email: str
    password: str


def get_configured_admin_credentials() -> Tuple[str, str]:
    """Retrieves administrator email and bcrypt password hash from environment without static defaults."""
    email = os.getenv("ADMIN_EMAIL", os.getenv("RAG_ADMIN_EMAIL", "")).strip().lower()
    pw_hash = os.getenv("ADMIN_PASSWORD_HASH", os.getenv("RAG_ADMIN_PASSWORD_HASH", "")).strip()
    return email, pw_hash


def verify_admin_credentials(email: str, password: str) -> bool:
    """
    Constant-time verification of administrator email and bcrypt password hash.
    Plaintext passwords are strictly forbidden in production and fail closed.
    """
    if not email or not password:
        return False
    conf_email, conf_pw_hash = get_configured_admin_credentials()
    if not conf_email:
        return False

    email_matches = secrets.compare_digest(email.strip().lower(), conf_email)
    env_mode = os.getenv("ENVIRONMENT", "development").lower()
    is_prod = env_mode in ("prod", "production") or os.getenv("STRICT_CONFIG", "false").lower() == "true"

    if conf_pw_hash:
        if conf_pw_hash.startswith("$2b$") or conf_pw_hash.startswith("$2a$") or conf_pw_hash.startswith("$2y$"):
            try:
                import bcrypt
                pw_matches = bcrypt.checkpw(password.encode("utf-8"), conf_pw_hash.encode("utf-8"))
                return email_matches and pw_matches
            except Exception as e:
                logger.error("[AUTH] Bcrypt credential check failed: %s", e)
                return False
        elif is_prod:
            logger.error("[AUTH] ADMIN_PASSWORD_HASH is not a valid bcrypt hash in production.")
            return False

    if is_prod:
        logger.error("[AUTH] Administrator login rejected: ADMIN_PASSWORD_HASH must be configured in production.")
        return False

    # Development-only plaintext fallback
    plain_pw = os.getenv("ADMIN_PASSWORD", os.getenv("RAG_ADMIN_PASSWORD", "")).strip()
    if plain_pw:
        pw_matches = secrets.compare_digest(password, plain_pw)
        return email_matches and pw_matches

    return False


@router.post("/login")
async def admin_login(payload: AdminLoginRequest, request: Request, response: Response):
    """
    Authenticates the system administrator using email and password.
    Issues a server-managed HttpOnly secure session cookie and returns a signed JWT bearer token.
    Fails closed with generic errors to prevent credential or account enumeration.
    """
    clean_email = payload.email.strip().lower()
    clean_password = payload.password.strip()

    if not verify_admin_credentials(clean_email, clean_password):
        from online.security.audit import SecurityEventType, get_audit_logger
        get_audit_logger().log_security_event(
            event_type=SecurityEventType.AUTH_FAILURE,
            action="admin_login",
            outcome="DENIED",
            client_ip=request.client.host if request.client else None,
            details={"reason": "invalid_credentials"},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Issue short-lived session token (3600 seconds = 1 hour)
    token = create_access_token(
        user_id=clean_email,
        tenant_id="nepal_ai_corp",
        role=Role.PLATFORM_ADMIN,
        expires_delta_seconds=3600,
        extra_claims={
            "email": clean_email,
            "is_admin": True,
        },
    )

    # Set server-managed secure session cookie for browser requests
    env_mode = os.getenv("ENVIRONMENT", "development").lower()
    is_prod = env_mode in ("prod", "production")
    response.set_cookie(
        key="rag_session",
        value=token,
        max_age=3600,
        httponly=True,
        secure=is_prod,
        samesite="lax",
        path="/",
    )

    from online.security.audit import SecurityEventType, get_audit_logger
    get_audit_logger().log_security_event(
        event_type=SecurityEventType.ADMIN_ACTION,
        action="admin_login",
        outcome="SUCCESS",
        principal_id=clean_email,
        client_ip=request.client.host if request.client else None,
        details={"role": "platform_admin"},
    )

    return {
        "status": "success",
        "access_token": token,
        "token_type": "bearer",
        "expires_in": 3600,
        "user": {
            "email": clean_email,
            "role": "platform_admin",
            "permissions": [p.value for p in ROLE_PERMISSIONS[Role.PLATFORM_ADMIN]],
        },
    }


@router.get("/me")
async def get_current_user_profile(user: AuthenticatedUser = Depends(get_current_user)):
    """Returns profile and permission details for the authenticated administrator."""
    return {
        "user_id": user.user_id,
        "tenant_id": user.tenant_id,
        "role": user.role,
        "permissions": [p.value if hasattr(p, "value") else str(p) for p in user.permissions],
        "is_admin": user.role in ("admin", "platform_admin"),
    }


@router.post("/logout")
async def admin_logout(request: Request, response: Response):
    """
    Clears the server-managed session cookie and revokes the active token in the revocation store.
    """
    cred = extract_credential(request)
    if cred and cred.count(".") == 2:
        try:
            payload = decode_access_token(cred)
            jti = payload.get("jti")
            exp = payload.get("exp")
            if jti:
                revoke_token(jti, expires_at=exp)
        except Exception:
            pass

    # Delete session cookie
    response.delete_cookie(
        key="rag_session",
        path="/",
        httponly=True,
        samesite="lax",
    )

    return {"status": "success", "message": "Successfully logged out and session revoked."}


@router.post("/stream-token")
async def issue_stream_token(
    user: AuthenticatedUser = Depends(get_current_user),
):
    """
    Issues a short-lived (60s), narrowly scoped stream token for browser Server-Sent Events (SSE).
    """
    token = create_stream_token(user, expires_in_seconds=60)
    return {
        "status": "success",
        "stream_token": token,
        "token_type": "Bearer",
        "expires_in": 60,
        "tenant_id": user.tenant_id,
    }
