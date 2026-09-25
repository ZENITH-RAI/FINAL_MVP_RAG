"""
Enterprise Multi-Tenant RAG Platform — Web Application Gateway.

Concise application entrypoint configuring:
- Lifecycle management (database pool, rate limiting, secret validation)
- Security middleware (CORS, security headers, observability)
- Global exception handlers (fail-closed, information leakage protection)
- Portal routes (/client, /admin, /) & Health probes (/health/live, /health/ready, /metrics)
- Modular APIRouters (auth, tenants, documents, ingest, query, superadmin)
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import time

import dotenv
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

# -----------------------------------------------------------------------------
# DIRECTORY & ENVIRONMENT SETUP
# -----------------------------------------------------------------------------
WEB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_DIR.parent
OFFLINE_DIR = PROJECT_ROOT / "offline"
ONLINE_DIR = PROJECT_ROOT / "online"

for p in [str(ONLINE_DIR), str(PROJECT_ROOT), str(OFFLINE_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

dotenv.load_dotenv(OFFLINE_DIR / ".env")
dotenv.load_dotenv(PROJECT_ROOT / ".env")

logger = logging.getLogger("web.app")

from online.db.pool import acquire_connection, close_db_pool, init_db_pool
from web.routers.common import (
    MAX_UPLOAD_SIZE_BYTES,
    MAX_UPLOAD_SIZE_MB,
    PDF_MAGIC_BYTES,
    PHASE10_API_URL,
    STORES_DIR,
    is_origin_whitelisted_for_tenant,
    sanitize_filename,
)

# -----------------------------------------------------------------------------
# LIFESPAN & APPLICATION INITIALIZATION
# -----------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager validating secrets, initializing database pool, and configuring rate limiter."""
    env = os.getenv("ENVIRONMENT", "").lower()
    strict = os.getenv("STRICT_CONFIG", "false").lower() == "true"
    if env in ("prod", "production") or strict:
        from online.security.secrets import validate_secrets_on_startup
        validate_secrets_on_startup(strict=strict)

    try:
        await init_db_pool()
    except Exception as e:
        logger.warning(f"Failed to initialize asyncpg pool: {e}")

    try:
        from web.rate_limiter import get_rate_limiter
        limiter = get_rate_limiter()
        await limiter.ensure_db_tables()
        await limiter._get_redis()
    except Exception as e:
        logger.warning(f"Failed to initialize rate limiter: {e}")

    yield

    try:
        from web.rate_limiter import get_rate_limiter
        await get_rate_limiter().close()
    except Exception:
        pass

    try:
        await close_db_pool()
    except Exception as e:
        logger.warning(f"Failed to close asyncpg pool: {e}")


app = FastAPI(
    title="Enterprise Multi-Tenant RAG Platform",
    version="2.0.0",
    lifespan=lifespan,
)

# -----------------------------------------------------------------------------
# MIDDLEWARE & SECURITY CONFIGURATION
# -----------------------------------------------------------------------------
from online.security.cors import configure_cors
configure_cors(app)

from online.security.headers import configure_security_headers
configure_security_headers(app)

try:
    from core.observability.middleware import ObservabilityMiddleware
    app.add_middleware(ObservabilityMiddleware)
except Exception as e:
    logger.warning("Could not add ObservabilityMiddleware: %s", e)

_SERVER_START_TIME: float = time.time()
_REQUEST_COUNTER: int = 0


@app.middleware("http")
async def track_web_gateway_metrics(request: Request, call_next):
    global _REQUEST_COUNTER
    _REQUEST_COUNTER += 1
    return await call_next(request)


@app.middleware("http")
async def dynamic_origin_cors_middleware(request: Request, call_next):
    """
    Enforces dynamic tenant domain whitelisting and CORS on embeddable endpoints:
    - Checks /api/phase10/stream, /api/query, /api/phase10/query, /api/widget/*
    - If Origin or Referer header is present, validates against tenant's allowed_domains.
    - Rejects unauthorized origins with 403 Forbidden.
    - Injects Access-Control-Allow-Origin and Access-Control-Allow-Credentials for whitelisted origins.
    """
    path = request.url.path.rstrip("/")
    is_guarded = (
        path in ("/api/phase10/stream", "/api/query", "/api/phase10/query")
        or path.startswith("/api/widget")
    )

    if not is_guarded:
        return await call_next(request)

    origin_header = request.headers.get("origin") or request.headers.get("referer")
    if not origin_header:
        return await call_next(request)

    # Resolve target tenant_id from query params, body, or X-Tenant-ID header
    tenant_id = request.query_params.get("tenant_id")
    if not tenant_id:
        tenant_id = request.headers.get("x-tenant-id")

    if not tenant_id and request.method in ("POST", "PUT", "PATCH"):
        content_type = request.headers.get("content-type", "")
        if "application/json" in content_type:
            try:
                body_bytes = await request.body()
                async def receive():
                    return {"type": "http.request", "body": body_bytes, "more_body": False}
                request = Request(request.scope, receive=receive)
                if body_bytes:
                    parsed_json = json.loads(body_bytes)
                    if isinstance(parsed_json, dict) and parsed_json.get("tenant_id"):
                        tenant_id = str(parsed_json["tenant_id"]).strip()
            except Exception:
                pass

    if not tenant_id:
        tenant_id = "nepal_ai_corp"

    is_whitelisted = await is_origin_whitelisted_for_tenant(origin_header, tenant_id)
    if not is_whitelisted:
        logger.warning(
            f"[ORIGIN REJECTED] Origin '{origin_header}' is not whitelisted for tenant '{tenant_id}'."
        )
        return JSONResponse(
            status_code=403,
            content={
                "detail": f"Forbidden: Domain '{origin_header}' is not authorized to embed the assistant for tenant '{tenant_id}'."
            },
        )

    # If CORS preflight OPTIONS request
    if request.method == "OPTIONS":
        acao = request.headers.get("origin") or origin_header
        return Response(
            status_code=200,
            headers={
                "Access-Control-Allow-Origin": acao,
                "Access-Control-Allow-Credentials": "true",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": request.headers.get("access-control-request-headers", "*"),
            },
        )

    response = await call_next(request)
    acao = request.headers.get("origin") or origin_header
    response.headers["Access-Control-Allow-Origin"] = acao
    response.headers["Access-Control-Allow-Credentials"] = "true"
    return response


# -----------------------------------------------------------------------------
# GLOBAL EXCEPTION HANDLERS
# -----------------------------------------------------------------------------
@app.exception_handler(HTTPException)
async def generic_http_exception_handler(request: Request, exc: HTTPException):
    """Sanitizes client HTTP error responses to prevent internal information leakage."""
    if exc.status_code >= 500:
        logger.error("[GATEWAY ERROR] %s %s - %s", request.method, request.url.path, exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": "An internal server error occurred. Please contact the administrator."},
            headers=getattr(exc, "headers", None),
        )
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
        headers=getattr(exc, "headers", None),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Catches unhandled exceptions and returns generic error without leaking stack trace."""
    logger.exception("[UNHANDLED EXCEPTION] %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred while processing the request."},
    )


# -----------------------------------------------------------------------------
# PORTAL ROUTES & STATIC PAGES
# -----------------------------------------------------------------------------
@app.get("/admin", response_class=HTMLResponse)
async def serve_admin_portal():
    """Serves the ZenithRAI RAG Admin Dashboard."""
    admin_path = WEB_DIR / "admin.html"
    if not admin_path.exists():
        admin_path = WEB_DIR / "admin" / "index.html"
    if not admin_path.exists():
        raise HTTPException(status_code=404, detail="Admin panel HTML not found")
    return admin_path.read_text(encoding="utf-8")


@app.get("/client", response_class=HTMLResponse)
async def serve_client_portal():
    """Serves the interactive Client Q&A interface."""
    client_path = WEB_DIR / "client.html"
    if not client_path.exists():
        client_path = WEB_DIR / "client" / "index.html"
    if not client_path.exists():
        raise HTTPException(status_code=404, detail="Client interface HTML not found")
    return client_path.read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    """Default root landing route - serves client portal if available, else admin."""
    client_path = WEB_DIR / "client.html"
    if client_path.exists():
        return client_path.read_text(encoding="utf-8")
    admin_path = WEB_DIR / "admin.html"
    if admin_path.exists():
        return admin_path.read_text(encoding="utf-8")
    raise HTTPException(status_code=404, detail="Landing page not found")


# -----------------------------------------------------------------------------
# OPERATIONS & HEALTH PROBES
# -----------------------------------------------------------------------------
@app.get("/api/health", tags=["Operations"])
@app.get("/health/live", tags=["Operations"])
@app.get("/livez", tags=["Operations"])
async def liveness_probe() -> JSONResponse:
    """Liveness probe reporting process uptime and event loop responsiveness."""
    return JSONResponse(
        status_code=200,
        content={
            "status": "alive",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "uptime_seconds": round(time.time() - _SERVER_START_TIME, 2),
            "service": "rag-web-gateway",
            "version": "2.0.0",
            "phase10_gateway_target": PHASE10_API_URL or "embedded",
        },
    )


@app.get("/health/ready", tags=["Operations"])
@app.get("/readyz", tags=["Operations"])
async def readiness_probe() -> JSONResponse:
    """Readiness probe validating database connectivity and configuration."""
    db_ok = False
    doc_count = 0
    try:
        async with acquire_connection() as conn:
            doc_count = await conn.fetchval("SELECT count(*) FROM document_chunks;")
        db_ok = True
    except Exception:
        db_ok = False

    status_code = 200 if db_ok else 503
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "ready" if db_ok else "unhealthy",
            "ready": db_ok,
            "database_connected": db_ok,
            "total_chunks_stored": doc_count,
            "pool_engine": "asyncpg",
            "gemini_api_configured": bool(os.getenv("GEMINI_API_KEY")),
            "phase10_gateway_target": PHASE10_API_URL or "embedded",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


@app.get("/metrics", tags=["Operations"])
async def metrics_endpoint() -> PlainTextResponse:
    """Prometheus-compatible plaintext metrics endpoint for monitoring."""
    uptime = int(time.time() - _SERVER_START_TIME)
    content = (
        f"# HELP rag_uptime_seconds Total seconds the service has been running\n"
        f"# TYPE rag_uptime_seconds counter\n"
        f"rag_uptime_seconds {uptime}\n"
        f"# HELP rag_requests_total Total number of HTTP requests processed\n"
        f"# TYPE rag_requests_total counter\n"
        f"rag_requests_total {_REQUEST_COUNTER}\n"
        f"# HELP rag_service_info Information about the service\n"
        f"# TYPE rag_service_info gauge\n"
        f'rag_service_info{{version="2.0.0",service="rag-web-gateway"}} 1\n'
    )
    return PlainTextResponse(content, media_type="text/plain; version=0.0.4; charset=utf-8")


# -----------------------------------------------------------------------------
# MODULAR API ROUTERS
# -----------------------------------------------------------------------------
from web.routers import (
    auth_router,
    documents_router,
    ingest_router,
    query_router,
    tenants_router,
)

app.include_router(auth_router)
app.include_router(tenants_router)
app.include_router(documents_router)
app.include_router(ingest_router)
app.include_router(query_router)

from online.superadmin_router import superadmin_router
app.include_router(superadmin_router)

try:
    from core.observability.middleware import observability_router
    app.include_router(observability_router)
except Exception:
    pass

# -----------------------------------------------------------------------------
# STATIC FILES MOUNT (CHAT WIDGET & ASSETS)
# -----------------------------------------------------------------------------
from fastapi.staticfiles import StaticFiles

(WEB_DIR / "static").mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")


if __name__ == "__main__":
    import uvicorn
    print("\n[STARTING] Enterprise Multi-Tenant RAG Web Gateway on http://127.0.0.1:8000 ...")
    uvicorn.run("web.app:app", host="127.0.0.1", port=8000, reload=True)
