"""
Central Authentication, Authorization, and Multi-Tenant Resolution Layer.

Guarantees:
1. Zero-trust tenant derivation: client-supplied tenant_id is never trusted blindly.
2. Dual production authentication mechanisms: Signed JWTs (HS256) and Structured API Keys with rotation/expiry.
3. Fail-closed authentication: rejects missing, expired, malformed, or revoked credentials with 401 Unauthorized.
4. Granular 5-tier Role-Based Access Control (RBAC): reader, uploader, corpus_manager, tenant_admin, platform_admin.
5. Strict cross-tenant boundary enforcement: returns 403 Forbidden on cross-tenant tampering.
6. Structured security audit event emission on authentication failures and boundary violations.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Union
import uuid

try:
    import redis
    from redis.exceptions import ConnectionError as RedisConnectionError
    from redis.exceptions import RedisError, TimeoutError as RedisTimeoutError
    REDIS_AVAILABLE = True
except ImportError:
    redis = None
    RedisConnectionError = ConnectionError
    RedisTimeoutError = TimeoutError
    RedisError = Exception
    REDIS_AVAILABLE = False

from dotenv import load_dotenv
from fastapi import Depends, HTTPException, Request, status
import jwt

# Load environment candidates
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if (_PROJECT_ROOT / "offline" / ".env").exists():
    load_dotenv(_PROJECT_ROOT / "offline" / ".env")
if (_PROJECT_ROOT / ".env").exists():
    load_dotenv(_PROJECT_ROOT / ".env")

logger = logging.getLogger("online.auth")


# -----------------------------------------------------------------------------
# 1. RBAC ROLES & PERMISSIONS MATRIX
# -----------------------------------------------------------------------------
class Role(str, Enum):
    """Hierarchical roles for multi-tenant access control."""
    READER = "reader"
    UPLOADER = "uploader"
    CORPUS_MANAGER = "corpus_manager"
    TENANT_ADMIN = "tenant_admin"
    PLATFORM_ADMIN = "platform_admin"


class Permission(str, Enum):
    """Explicit functional capabilities."""
    READ = "read"                     # Query, stream, inspect own sessions, get feedback
    INGEST = "ingest"                 # Upload documents, run offline ingestion into own tenant
    CORPUS_MANAGE = "corpus_manage"   # Activate/deactivate corpus versions, delete tenant documents, review feedback
    TENANT_ADMIN = "tenant_admin"     # Invalidate tenant cache, manage tenant keys, view tenant diagnostics
    PLATFORM_ADMIN = "platform_admin" # Global purge, tenant enumeration, global cache clear, cluster diagnostics


# Explicit permission mapping per role
ROLE_PERMISSIONS: Dict[Role, Set[Permission]] = {
    Role.READER: {
        Permission.READ,
    },
    Role.UPLOADER: {
        Permission.READ,
        Permission.INGEST,
    },
    Role.CORPUS_MANAGER: {
        Permission.READ,
        Permission.INGEST,
        Permission.CORPUS_MANAGE,
    },
    Role.TENANT_ADMIN: {
        Permission.READ,
        Permission.INGEST,
        Permission.CORPUS_MANAGE,
        Permission.TENANT_ADMIN,
    },
    Role.PLATFORM_ADMIN: {
        Permission.READ,
        Permission.INGEST,
        Permission.CORPUS_MANAGE,
        Permission.TENANT_ADMIN,
        Permission.PLATFORM_ADMIN,
    },
}


def normalize_role(role_str: str) -> Role:
    """Maps legacy strings and aliases to standardized Role enum."""
    clean = (role_str or "").strip().lower()
    if clean in ("admin", "platform_admin", "superadmin"):
        return Role.PLATFORM_ADMIN
    if clean in ("tenant_admin", "org_admin"):
        return Role.TENANT_ADMIN
    if clean in ("corpus_manager", "manager"):
        return Role.CORPUS_MANAGER
    if clean in ("uploader", "writer", "ingest"):
        return Role.UPLOADER
    return Role.READER


# -----------------------------------------------------------------------------
# 2. AUTHENTICATED USER ENTITY
# -----------------------------------------------------------------------------
@dataclass
class AuthenticatedUser:
    """Represents a validated caller with resolved tenant scope and permissions."""
    api_key: str
    tenant_id: str
    role: str = "reader"
    user_id: Optional[str] = None
    permissions: Set[Permission] = field(default_factory=set)

    def __post_init__(self):
        norm = normalize_role(self.role)
        self.role = norm.value
        # If permissions not explicitly provided, derive from role
        if not self.permissions:
            self.permissions = set(ROLE_PERMISSIONS.get(norm, {Permission.READ}))

    @property
    def is_admin(self) -> bool:
        """Backward-compatible property: True if caller possesses admin privileges."""
        return self.is_platform_admin

    @property
    def is_platform_admin(self) -> bool:
        return Permission.PLATFORM_ADMIN in self.permissions or self.role == Role.PLATFORM_ADMIN.value

    @property
    def is_tenant_admin(self) -> bool:
        return Permission.TENANT_ADMIN in self.permissions or self.is_platform_admin

    def has_permission(self, permission: Permission) -> bool:
        """Verifies whether caller possesses a specific permission."""
        return permission in self.permissions

    @property
    def principal_id(self) -> str:
        """Returns a stable, privacy-preserving principal identifier derived from credential."""
        if self.user_id and self.user_id.strip():
            return f"user_{self.user_id.strip()}"
        if not self.api_key or self.api_key == "dev_bypass":
            return f"dev_{self.tenant_id}"
        h = hashlib.sha256(self.api_key.encode("utf-8")).hexdigest()[:16]
        return f"principal_{h}"

    @property
    def username(self) -> str:
        """Returns username or principal identifier."""
        return self.user_id or self.principal_id


# -----------------------------------------------------------------------------
# 3. SIGNED JWT & DISTRIBUTED REVOCATION INFRASTRUCTURE (REDIS + FALLBACK)
# -----------------------------------------------------------------------------
class TokenRevocationStore:
    """
    Distributed, Redis-backed JWT token revocation store with high-availability
    thread-safe local in-memory fallback.

    Architecture:
    - Multi-worker / container deployments: token revocation is published to Redis
      under `rag:jwt:revoked:{jti}` with an explicit TTL matching token expiration.
    - Automatic fallback: If Redis is offline or disconnected, state is preserved in
      a thread-safe TTL-bounded memory store, preventing service disruption.
    """

    def __init__(
        self,
        redis_url: Optional[str] = None,
        key_prefix: str = "rag:jwt:revoked:",
        default_ttl_seconds: int = 86400,
        redis_client: Optional[Any] = None,
    ):
        self.redis_url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self.key_prefix = key_prefix
        self.default_ttl = int(os.getenv("RAG_JWT_REVOCATION_TTL_SECONDS", str(default_ttl_seconds)))

        self._redis = redis_client
        self._connected: bool = redis_client is not None
        self._last_conn_attempt: float = 0.0
        self._reconnect_interval: float = 10.0  # seconds between reconnect tries

        # Local fallback: jti -> expires_at_timestamp (float)
        self._local_store: Dict[str, float] = {}
        self._lock = threading.Lock()

    def _get_redis(self) -> Optional[Any]:
        """Lazy-initializes synchronous Redis client with reconnect backoff."""
        if not REDIS_AVAILABLE:
            return None
        if self._redis is not None:
            return self._redis

        now = time.time()
        if (now - self._last_conn_attempt) < self._reconnect_interval and not self._connected:
            return None

        self._last_conn_attempt = now
        try:
            client = redis.Redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=1.0,
                socket_timeout=1.0,
                health_check_interval=30,
            )
            client.ping()
            self._redis = client
            self._connected = True
            logger.info("[AUTH] Connected to Redis at %s for JWT revocation registry.", self.redis_url)
            return self._redis
        except Exception as exc:
            self._connected = False
            self._redis = None
            logger.debug(
                "[AUTH] Redis unreachable at %s (%s). Using thread-safe in-memory revocation fallback.",
                self.redis_url,
                exc,
            )
            return None

    def revoke(
        self,
        jti: str,
        expires_at: Optional[Union[datetime, int, float]] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        """
        Marks a token JTI as revoked.
        TTL is determined from expires_at, explicit ttl_seconds, or default_ttl.
        """
        if not jti or not jti.strip():
            return
        clean_jti = jti.strip()
        now = time.time()

        if ttl_seconds is not None and ttl_seconds > 0:
            ttl = int(ttl_seconds)
        elif expires_at is not None:
            if isinstance(expires_at, datetime):
                exp_ts = expires_at.timestamp()
            else:
                exp_ts = float(expires_at)
            ttl = max(1, int(exp_ts - now))
        else:
            ttl = self.default_ttl

        with self._lock:
            self._local_store[clean_jti] = now + ttl
            self._prune_expired_local(now)

        r = self._get_redis()
        if r is not None:
            try:
                r.set(f"{self.key_prefix}{clean_jti}", str(int(now)), ex=ttl)
            except Exception as exc:
                logger.warning("[AUTH] Failed writing revocation to Redis for JTI %s: %s", clean_jti, exc)

    def is_revoked(self, jti: str) -> bool:
        """Checks if a JTI has been revoked in Redis or local store."""
        if not jti or not jti.strip():
            return False
        clean_jti = jti.strip()
        now = time.time()

        r = self._get_redis()
        if r is not None:
            try:
                val = r.get(f"{self.key_prefix}{clean_jti}")
                if val is not None:
                    return True
            except Exception as exc:
                logger.warning("[AUTH] Redis lookup error for JTI %s: %s. Checking local store.", clean_jti, exc)

        with self._lock:
            exp = self._local_store.get(clean_jti)
            if exp is not None:
                if exp > now:
                    return True
                del self._local_store[clean_jti]
        return False

    def unrevoke(self, jti: str) -> None:
        """Removes a JTI from revocation registry (for testing/admin rollback)."""
        if not jti:
            return
        clean_jti = jti.strip()
        with self._lock:
            self._local_store.pop(clean_jti, None)
        r = self._get_redis()
        if r is not None:
            try:
                r.delete(f"{self.key_prefix}{clean_jti}")
            except Exception:
                pass

    def clear(self) -> None:
        """Clears local revocation store."""
        with self._lock:
            self._local_store.clear()

    def all_revoked(self) -> Set[str]:
        """Returns set of active revoked JTIs from local store."""
        now = time.time()
        with self._lock:
            self._prune_expired_local(now)
            return set(self._local_store.keys())

    def _prune_expired_local(self, now: float) -> None:
        expired = [k for k, v in self._local_store.items() if v <= now]
        for k in expired:
            del self._local_store[k]


_REVOCATION_STORE: Optional[TokenRevocationStore] = None


def get_revocation_store() -> TokenRevocationStore:
    """Returns singleton TokenRevocationStore instance."""
    global _REVOCATION_STORE
    if _REVOCATION_STORE is None:
        _REVOCATION_STORE = TokenRevocationStore()
    return _REVOCATION_STORE


def set_revocation_store(store: TokenRevocationStore) -> None:
    """Sets custom TokenRevocationStore (primarily for testing and mock injection)."""
    global _REVOCATION_STORE
    _REVOCATION_STORE = store


class _RevokedJtisProxy:
    """Set-compatible proxy wrapping TokenRevocationStore for full backward compatibility."""

    def __contains__(self, jti: object) -> bool:
        if isinstance(jti, str):
            return get_revocation_store().is_revoked(jti)
        return False

    def add(self, jti: str) -> None:
        get_revocation_store().revoke(str(jti))

    def discard(self, jti: str) -> None:
        get_revocation_store().unrevoke(str(jti))

    def remove(self, jti: str) -> None:
        get_revocation_store().unrevoke(str(jti))

    def clear(self) -> None:
        get_revocation_store().clear()

    def __iter__(self):
        return iter(get_revocation_store().all_revoked())

    def __len__(self) -> int:
        return len(get_revocation_store().all_revoked())

    def __repr__(self) -> str:
        return f"<RevokedJtisProxy count={len(self)}>"


_REVOKED_JTIS: Any = _RevokedJtisProxy()


def get_jwt_secret() -> str:
    """Retrieves the JWT signing secret from environment; fails closed if missing."""
    secret = os.getenv("RAG_JWT_SECRET", os.getenv("JWT_SECRET_KEY", "")).strip()
    if not secret:
        raise RuntimeError("Security configuration error: RAG_JWT_SECRET must be configured in environment.")
    return secret


def create_access_token(
    user_id: str,
    tenant_id: str,
    role: Union[Role, str] = Role.READER,
    expires_delta_seconds: int = 3600,
    extra_claims: Optional[Dict[str, Any]] = None,
) -> str:
    """Generates a signed JWT with standard subject, tenant, role, and expiry claims."""
    norm_role = normalize_role(role.value if isinstance(role, Role) else role)
    now = datetime.now(timezone.utc)
    jti = uuid.uuid4().hex

    payload: Dict[str, Any] = {
        "iss": "rag-service",
        "aud": "rag-api",
        "sub": str(user_id).strip(),
        "tenant_id": str(tenant_id).strip(),
        "role": norm_role.value,
        "permissions": [p.value for p in ROLE_PERMISSIONS[norm_role]],
        "iat": int(now.timestamp()),
        "exp": int(now.timestamp() + expires_delta_seconds),
        "jti": jti,
    }

    if extra_claims:
        payload.update(extra_claims)

    return jwt.encode(payload, get_jwt_secret(), algorithm="HS256")


def get_jwt_old_secrets() -> List[str]:
    """Retrieves previous JWT secrets for zero-downtime key rotation."""
    raw = os.getenv("RAG_JWT_OLD_SECRETS", os.getenv("JWT_OLD_SECRETS", "")).strip()
    if not raw:
        return []
    return [s.strip() for s in raw.split(",") if s.strip()]


def decode_access_token(token: str) -> Dict[str, Any]:
    """
    Decodes and cryptographically verifies a signed JWT.
    Enforces signature, expiration, issuer, audience, and revocation checks.
    Supports zero-downtime key rotation via RAG_JWT_OLD_SECRETS candidate validation.
    Returns generic errors on any failure to prevent information leakage.
    """
    try:
        active_secret = get_jwt_secret()
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication service configuration error.",
        )

    candidate_secrets = [active_secret] + get_jwt_old_secrets()

    payload = None
    last_err: Optional[Exception] = None

    for secret in candidate_secrets:
        try:
            payload = jwt.decode(
                token,
                secret,
                algorithms=["HS256"],
                audience="rag-api",
                issuer="rag-service",
                options={"require": ["exp", "sub", "tenant_id"]},
            )
            break
        except jwt.ExpiredSignatureError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired authentication credentials.",
                headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
            )
        except jwt.PyJWTError as e:
            last_err = e
            continue

    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication credentials.",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        )

    # Check revocation via distributed revocation store
    jti = payload.get("jti")
    if jti and get_revocation_store().is_revoked(jti):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication credentials.",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        )

    return payload


def revoke_token(
    jti: str,
    expires_at: Optional[Union[datetime, int, float]] = None,
    ttl_seconds: Optional[int] = None,
) -> None:
    """Revokes a JWT token by adding its jti to the distributed revocation registry."""
    if jti and jti.strip():
        get_revocation_store().revoke(jti.strip(), expires_at=expires_at, ttl_seconds=ttl_seconds)


# -----------------------------------------------------------------------------
# 4. STRUCTURED API KEYS PARSING & ROTATION METADATA
# -----------------------------------------------------------------------------
def _parse_tenant_api_keys() -> Dict[str, Dict[str, Any]]:
    """
    Parses RAG_TENANT_API_KEYS from environment.
    Supports:
    1. Rich JSON metadata:
       '{"key1": {"tenant_id": "tenant1", "role": "uploader", "expires_at": "2027-01-01T00:00:00Z", "revoked": false}}'
    2. Simple JSON mapping:
       '{"key1": "tenant1", "key2": "tenant2"}'
    3. Comma-delimited pairs:
       'key1:tenant1,key2:tenant2'
    """
    raw = os.getenv("RAG_TENANT_API_KEYS", "").strip()
    if not raw:
        return {}

    if raw.startswith("{"):
        try:
            data = json.loads(raw)
            result = {}
            for k, v in data.items():
                if isinstance(v, str):
                    result[k] = {
                        "tenant_id": v.strip(),
                        "role": "reader",
                        "expires_at": None,
                        "revoked": False,
                    }
                elif isinstance(v, dict):
                    result[k] = {
                        "tenant_id": v.get("tenant_id", "default").strip(),
                        "role": v.get("role", "reader"),
                        "expires_at": v.get("expires_at"),
                        "revoked": bool(v.get("revoked", False)),
                    }
            return result
        except Exception as e:
            logger.warning(f"Failed to parse RAG_TENANT_API_KEYS as JSON: {e}")

    result = {}
    for part in raw.split(","):
        part = part.strip()
        if ":" in part:
            k, v = part.split(":", 1)
            result[k.strip()] = {
                "tenant_id": v.strip(),
                "role": "reader",
                "expires_at": None,
                "revoked": False,
            }
    return result


def _is_credential_expired(expires_at_val: Optional[Union[str, float, int]]) -> bool:
    """Checks if an expiration timestamp has passed."""
    if not expires_at_val:
        return False
    try:
        now_ts = datetime.now(timezone.utc).timestamp()
        if isinstance(expires_at_val, (int, float)):
            return now_ts > expires_at_val
        # Parse ISO-8601 string
        dt = datetime.fromisoformat(str(expires_at_val).replace("Z", "+00:00"))
        return now_ts > dt.timestamp()
    except Exception:
        return False


def create_stream_token(
    user: AuthenticatedUser,
    expires_in_seconds: int = 60,
) -> str:
    """
    Issues a short-lived (default 60s), narrowly scoped stream token for browser Server-Sent Events (SSE).
    Cannot be used for administrative operations or non-streaming routes.
    """
    now = datetime.now(timezone.utc)
    jti = uuid.uuid4().hex

    payload: Dict[str, Any] = {
        "iss": "rag-service",
        "aud": "rag-api",
        "sub": user.principal_id,
        "tenant_id": user.tenant_id,
        "role": user.role,
        "permissions": [Permission.READ.value],
        "purpose": "sse_stream",
        "token_type": "stream_token",
        "iat": int(now.timestamp()),
        "exp": int(now.timestamp() + expires_in_seconds),
        "jti": jti,
    }
    return jwt.encode(payload, get_jwt_secret(), algorithm="HS256")


# -----------------------------------------------------------------------------
# 5. CREDENTIAL EXTRACTION
# -----------------------------------------------------------------------------
def extract_credential(request: Request) -> Optional[str]:
    """
    Extracts authentication credential from request headers, secure session cookie, or stream token query param.
    Supported locations:
      1. 'X-API-Key' header
      2. 'Authorization: Bearer <key_or_token>' header
      3. 'rag_session' or 'session_token' HttpOnly cookie (for browser session)
      4. 'stream_token' query parameter (for browser EventSource / SSE ONLY)

    NOTE: Passing raw API keys in query parameters is strictly forbidden and rejected.
    """
    api_key = request.headers.get("X-API-Key")
    if api_key and api_key.strip():
        return api_key.strip()

    auth_header = request.headers.get("Authorization")
    if auth_header and auth_header.strip():
        val = auth_header.strip()
        if val.lower().startswith("bearer "):
            val = val[7:].strip()
        return val

    # Server-managed secure session cookie for browser login
    cookie_token = request.cookies.get("rag_session") or request.cookies.get("session_token")
    if cookie_token and cookie_token.strip():
        return cookie_token.strip()

    # Narrowly scoped, short-lived server-issued stream token for browser SSE
    stream_token = request.query_params.get("stream_token")
    if stream_token and stream_token.strip():
        return stream_token.strip()

    return None


extract_api_key = extract_credential  # Backward-compatible alias


# -----------------------------------------------------------------------------
# 6. AUTHENTICATION & IDENTITY RESOLUTION DEPENDENCY
# -----------------------------------------------------------------------------
def _bind_user_context(user: AuthenticatedUser, request: Request) -> AuthenticatedUser:
    """Binds authenticated user identity to request state and DB contextvars."""
    if hasattr(request, "state"):
        request.state.user = user
    try:
        from online.db.pool import set_current_tenant_context
        set_current_tenant_context(user.tenant_id, is_platform_admin=user.is_platform_admin)
    except Exception:
        pass
    return user


async def get_current_user(request: Request) -> AuthenticatedUser:
    """
    FastAPI dependency validating the caller's credentials and resolving their identity.
    Accepts signed JWTs, session cookies, or validated API keys.
    Fails closed (401 Unauthorized) if credentials are missing, invalid, expired, or revoked.
    """
    dev_bypass = os.getenv("RAG_AUTH_DEV_BYPASS", "false").strip().lower() in ("true", "1", "yes")
    admin_key = os.getenv("RAG_ADMIN_API_KEY", "").strip()
    tenant_keys = _parse_tenant_api_keys()

    cred = extract_credential(request)
    client_ip = request.client.host if request.client else None

    # Lazy-load audit logger to prevent circular imports
    from online.security.audit import SecurityEventType, get_audit_logger
    audit_logger = get_audit_logger()

    # If no credentials supplied or explicit dev bypass key
    if not cred or (dev_bypass and cred in ("dev", "dev_bypass")):
        if dev_bypass:
            default_tenant = os.getenv("RAG_DEV_DEFAULT_TENANT", "nepal_ai_corp").strip()
            logger.warning(
                f"[AUTH INSECURE BYPASS ACTIVE] Unauthenticated request granted access as admin under tenant '{default_tenant}'"
            )
            user = AuthenticatedUser(
                api_key="dev_bypass",
                tenant_id=default_tenant,
                role=Role.PLATFORM_ADMIN.value,
                user_id="dev_admin",
            )
            return _bind_user_context(user, request)

        audit_logger.log_security_event(
            event_type=SecurityEventType.AUTH_FAILURE,
            action=f"{request.method} {request.url.path}",
            outcome="DENIED",
            client_ip=client_ip,
            details={"reason": "missing_credentials"},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing authentication credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # 1. Check if credential is a Signed JWT (contains standard 3-part structure)
    if cred.count(".") == 2 and not cred.startswith("key-"):
        try:
            payload = decode_access_token(cred)
            user_id = payload.get("sub")
            tenant_id = payload.get("tenant_id")
            role_str = payload.get("role", "reader")
            raw_perms = payload.get("permissions", [])

            # If credential is a stream token, verify it is only presented on streaming endpoints
            if payload.get("token_type") == "stream_token" or payload.get("purpose") == "sse_stream":
                path = request.url.path
                is_stream_route = any(p in path for p in ("/stream", "/sse", "/events"))
                if not is_stream_route:
                    audit_logger.log_security_event(
                        event_type=SecurityEventType.ACCESS_DENIED,
                        action=f"{request.method} {path}",
                        outcome="DENIED",
                        principal_id=user_id,
                        tenant_id=tenant_id,
                        client_ip=client_ip,
                        details={"reason": "stream_token_used_on_non_stream_endpoint"},
                    )
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Forbidden: Stream tokens can only be used on SSE streaming endpoints.",
                    )

            permissions = {Permission(p) for p in raw_perms if p in Permission.__members__.values()}
            user = AuthenticatedUser(
                api_key=cred,
                tenant_id=tenant_id,
                role=role_str,
                user_id=user_id,
                permissions=permissions,
            )
            return _bind_user_context(user, request)
        except HTTPException:
            audit_logger.log_security_event(
                event_type=SecurityEventType.AUTH_FAILURE,
                action=f"{request.method} {request.url.path}",
                outcome="DENIED",
                client_ip=client_ip,
                details={"reason": "invalid_or_expired_jwt"},
            )
            raise

    # 2. Check Admin API Key
    if admin_key and cred == admin_key:
        target_tenant = (
            request.query_params.get("tenant_id")
            or request.headers.get("X-Tenant-ID")
            or "admin_global"
        )
        user = AuthenticatedUser(
            api_key=cred,
            tenant_id=target_tenant,
            role=Role.PLATFORM_ADMIN.value,
            user_id="admin_service",
        )
        return _bind_user_context(user, request)

    # 3. Check Tenant API Keys
    if cred in tenant_keys:
        info = tenant_keys[cred]

        # Check Revocation
        if info.get("revoked"):
            audit_logger.log_security_event(
                event_type=SecurityEventType.AUTH_FAILURE,
                action=f"{request.method} {request.url.path}",
                outcome="DENIED",
                tenant_id=info["tenant_id"],
                client_ip=client_ip,
                details={"reason": "api_key_revoked"},
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing authentication credentials.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        # Check Expiration
        if _is_credential_expired(info.get("expires_at")):
            audit_logger.log_security_event(
                event_type=SecurityEventType.AUTH_FAILURE,
                action=f"{request.method} {request.url.path}",
                outcome="DENIED",
                tenant_id=info["tenant_id"],
                client_ip=client_ip,
                details={"reason": "api_key_expired"},
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing authentication credentials.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        user = AuthenticatedUser(
            api_key=cred,
            tenant_id=info["tenant_id"],
            role=info["role"],
        )
        return _bind_user_context(user, request)

    # 4. Invalid Credential
    audit_logger.log_security_event(
        event_type=SecurityEventType.AUTH_FAILURE,
        action=f"{request.method} {request.url.path}",
        outcome="DENIED",
        client_ip=client_ip,
        details={"reason": "invalid_api_key_or_token"},
    )
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing authentication credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_current_user_optional(request: Request) -> Optional[AuthenticatedUser]:
    """
    FastAPI dependency resolving caller identity if credentials are provided,
    otherwise returning None gracefully for public/unauthenticated endpoints.
    """
    cred = extract_credential(request)
    if not cred:
        return None
    try:
        return await get_current_user(request)
    except HTTPException:
        return None


# -----------------------------------------------------------------------------
# 7. SERVER-SIDE RBAC DEPENDENCY FACTORIES
# -----------------------------------------------------------------------------
def require_permission(required_permission: Permission) -> Callable:
    """
    FastAPI dependency factory enforcing that caller possesses a required permission.
    Returns 401 if unauthenticated, 403 if authenticated but lacking permission.
    """
    async def _dependency(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
        if not user.has_permission(required_permission):
            from online.security.audit import SecurityEventType, get_audit_logger
            get_audit_logger().log_security_event(
                event_type=SecurityEventType.ACCESS_DENIED,
                action=f"require_permission:{required_permission.value}",
                outcome="DENIED",
                principal_id=user.principal_id,
                tenant_id=user.tenant_id,
                details={
                    "user_role": user.role,
                    "required_permission": required_permission.value,
                },
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Forbidden: Administrative privileges required for this operation. Required permission: '{required_permission.value}'.",
            )
        return user

    return _dependency


def require_role(min_role: Role) -> Callable:
    """FastAPI dependency factory enforcing a minimum role."""
    min_permissions = ROLE_PERMISSIONS[min_role]

    async def _dependency(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
        if not min_permissions.issubset(user.permissions):
            from online.security.audit import SecurityEventType, get_audit_logger
            get_audit_logger().log_security_event(
                event_type=SecurityEventType.ACCESS_DENIED,
                action=f"require_role:{min_role.value}",
                outcome="DENIED",
                principal_id=user.principal_id,
                tenant_id=user.tenant_id,
                details={
                    "user_role": user.role,
                    "required_role": min_role.value,
                },
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Forbidden: Operation requires at least '{min_role.value}' role.",
            )
        return user

    return _dependency


# Standard dependency shortcuts
require_admin = require_permission(Permission.PLATFORM_ADMIN)
require_tenant_admin = require_permission(Permission.TENANT_ADMIN)
require_uploader = require_permission(Permission.INGEST)
require_corpus_manager = require_permission(Permission.CORPUS_MANAGE)


# -----------------------------------------------------------------------------
# 8. AUTHORITATIVE TENANT SCOPING
# -----------------------------------------------------------------------------
def enforce_tenant_scope(
    user: AuthenticatedUser,
    requested_tenant_id: Optional[str] = None,
    request: Optional[Request] = None,
) -> str:
    """
    Authoritatively validates and resolves the tenant ID for any operation:
      - If user is platform_admin: allowed to act on requested_tenant_id (or user context).
      - If user is regular tenant: requested_tenant_id MUST match user.tenant_id.
        Any attempt to access another tenant raises 403 Forbidden and emits an audit event.
    """
    if requested_tenant_id is None or not requested_tenant_id.strip():
        return user.tenant_id

    req_tenant = requested_tenant_id.strip()

    # Platform administrators are authorized to operate across tenant boundaries
    if user.is_platform_admin:
        if req_tenant != user.tenant_id and req_tenant != "admin_global":
            try:
                from online.security.audit import SecurityEventType, get_audit_logger
                get_audit_logger().log_security_event(
                    event_type=SecurityEventType.TENANT_CHANGE,
                    action="admin_tenant_assumption",
                    outcome="SUCCESS",
                    principal_id=user.principal_id,
                    tenant_id=user.tenant_id,
                    target_tenant_id=req_tenant,
                )
            except Exception:
                pass
        return req_tenant

    # Regular tenant attempting cross-tenant access
    if req_tenant != user.tenant_id:
        logger.warning(
            f"[SECURITY VIOLATION] Principal '{user.principal_id}' of tenant '{user.tenant_id}' "
            f"attempted unauthorized access to tenant '{req_tenant}'"
        )
        try:
            from online.security.audit import SecurityEventType, get_audit_logger
            get_audit_logger().log_security_event(
                event_type=SecurityEventType.ACCESS_DENIED,
                action="cross_tenant_access",
                outcome="DENIED",
                principal_id=user.principal_id,
                tenant_id=user.tenant_id,
                target_tenant_id=req_tenant,
                details={"violation": "cross_tenant_access_attempt"},
            )
        except Exception:
            pass

        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Forbidden: Authenticated tenant '{user.tenant_id}' cannot access resources of tenant '{req_tenant}'.",
        )

    return user.tenant_id
