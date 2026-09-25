"""
Enterprise CORS Security Configuration for ZenithRAI RAG Platform.

Enforces:
1. Strict origin validation via configurable whitelist (RAG_CORS_ALLOWED_ORIGINS).
2. Mutual exclusivity of wildcard origins ('*') and credential sharing (allow_credentials).
3. Explicit HTTP methods and headers restrictions instead of wildcard reflection.
4. Preflight cache bounding (max_age).
"""

import os
from typing import List, Tuple
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


_DEFAULT_LOCAL_ORIGINS = [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
]

_ALLOWED_METHODS = ["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD"]

_ALLOWED_HEADERS = [
    "Authorization",
    "Content-Type",
    "X-API-Key",
    "X-Tenant-ID",
    "X-Request-ID",
    "Accept",
    "Origin",
    "User-Agent",
    "X-Requested-With",
]

_EXPOSE_HEADERS = [
    "Content-Length",
    "Content-Type",
    "X-Request-ID",
    "Retry-After",
    "WWW-Authenticate",
]


def get_cors_configuration() -> Tuple[List[str], bool, List[str], List[str], List[str], int]:
    """
    Parses and returns a hardened CORS configuration based on environment:
    Returns (origins, allow_credentials, methods, headers, expose_headers, max_age).
    """
    raw_origins = os.getenv("RAG_CORS_ALLOWED_ORIGINS", os.getenv("CORS_ORIGINS", "")).strip()

    if raw_origins:
        origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
    else:
        is_prod = os.getenv("ENVIRONMENT", "development").strip().lower() in ("prod", "production") or os.getenv("STRICT_CONFIG", "false").strip().lower() == "true"
        if is_prod:
            raise RuntimeError("RAG_CORS_ALLOWED_ORIGINS must be explicitly configured in production. Defaulting to localhost is forbidden.")
        # Safe default for development/local execution
        origins = list(_DEFAULT_LOCAL_ORIGINS)

    # Security check: If wildcard origin is requested, credentials MUST NOT be enabled
    # to adhere to W3C CORS and prevent cross-origin credential harvesting.
    allow_credentials = "*" not in origins

    return origins, allow_credentials, _ALLOWED_METHODS, _ALLOWED_HEADERS, _EXPOSE_HEADERS, 600


def configure_cors(app: FastAPI) -> None:
    """
    Applies production-grade CORS controls to a FastAPI application.
    """
    origins, allow_credentials, methods, headers, expose_headers, max_age = get_cors_configuration()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=allow_credentials,
        allow_methods=methods,
        allow_headers=headers,
        expose_headers=expose_headers,
        max_age=max_age,
    )
