"""
Shared utilities, constants, and helper functions for web routers.
"""

import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from fastapi import HTTPException, Request, status
import psycopg2

logger = logging.getLogger("web.routers.common")

# -----------------------------------------------------------------------------
# DIRECTORY SETUP
# -----------------------------------------------------------------------------
WEB_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = WEB_DIR.parent
OFFLINE_DIR = PROJECT_ROOT / "offline"
ONLINE_DIR = PROJECT_ROOT / "online"
STORES_DIR = OFFLINE_DIR / "stores"

# Add online to sys.path
if str(ONLINE_DIR) not in sys.path:
    sys.path.insert(0, str(ONLINE_DIR))

# -----------------------------------------------------------------------------
# CONSTANTS & CONFIGURATION
# -----------------------------------------------------------------------------
MAX_UPLOAD_SIZE_MB = int(os.getenv("RAG_MAX_UPLOAD_SIZE_MB", "50"))
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
PDF_MAGIC_BYTES = b"%PDF-"
PHASE10_API_URL = os.getenv("PHASE10_API_URL", "").strip().rstrip("/")


def sanitize_filename(filename: str) -> str:
    """
    Sanitizes an uploaded filename to prevent directory traversal and filesystem attacks.
    Extracts base filename, removes path traversal markers, and restricts to safe characters.
    """
    if not filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Filename cannot be empty.")
    base = Path(filename).name
    base = base.strip(". \t\r\n")
    if not base:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid filename after sanitization.")
    clean = re.sub(r"[^a-zA-Z0-9_.-]", "_", base)
    if not clean.lower().endswith(".pdf"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Only PDF documents (.pdf) are supported.")
    return clean


def format_sse_event(event: str, data: Any) -> str:
    """
    Formats a Server-Sent Event (SSE) according to W3C SSE specifications.
    Ensures that if the data string/JSON contains newlines, each line is prefixed
    with 'data: ' so standard SSE parsers do not drop lines or break event boundaries.
    """
    if isinstance(data, (dict, list)):
        payload = json.dumps(data, default=str)
    else:
        payload = str(data) if data is not None else ""
    lines = payload.splitlines()
    if not lines:
        lines = [""]
    data_lines = "\n".join(f"data: {line}" for line in lines)
    return f"event: {event}\n{data_lines}\n\n"


def get_db_connection():
    """Fallback synchronous connection for legacy offline routines."""
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", 5432)),
        user=os.getenv("POSTGRES_USER", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD", "zenith123"),
        dbname=os.getenv("POSTGRES_DB", "Ragstore"),
    )


def load_offline_modules():
    """Loads offline pipeline phases 1-6 using standard Python package imports."""
    import importlib
    p1 = importlib.import_module("offline.phase1_ingestion.ingestion")
    import offline.phase2_chunking as p2
    import offline.phase4_normalization as p4
    import offline.phase3_metadata as p3
    import offline.phase5_embedding as p5
    import offline.phase6_storage as p6
    return p1, p2, p4, p3, p5, p6


def get_cache_manager():
    """Returns the tenant semantic cache manager for corpus lifecycle and cache invalidation."""
    try:
        from online.controller.default_all_phase import get_default_config
        ctrl = get_default_config()
        sess = ctrl.create_session(tenant_id="default")
        return getattr(sess, "_cache_manager", None)
    except Exception:
        return None


def get_pgvector_store():
    """Retrieves an instance of PgVectorStore configured from default settings."""
    from offline.phase6_storage.store import PgVectorStore
    from core.config import get_default_config
    config = get_default_config()
    db_cfg = getattr(config, "database", None)
    return PgVectorStore(config=db_cfg)


async def check_tenant_rate_limit(request: Request, tenant_id: str, user: Optional[Any] = None):
    """
    Enforces dual-tier rate limiting strictly scoped to tenant_id:
    1. Per-user rate limit: X requests per Y minute(s) (Redis sliding window)
    2. Per-company rate limit: Z requests per (1) month (Redis atomic counter + DB sync)
    """
    from web.rate_limiter import get_rate_limiter
    clean_tenant = tenant_id.strip() if tenant_id else "nepal_ai_corp"
    await get_rate_limiter().check_and_record(request, clean_tenant, user=user)


async def is_origin_whitelisted_for_tenant(origin: str, tenant_id: str) -> bool:
    """
    Validates whether an incoming origin / referer domain is whitelisted for the tenant.
    - Extracts hostname from origin / referer.
    - Bypasses validation for localhost and 127.0.0.1.
    - Queries PostgreSQL tenants table for tenant's custom_knobs -> 'allowed_domains'.
    - Supports exact domain match (e.g. 'example.com') and wildcard subdomains (e.g. '*.example.com').
    """
    if not origin:
        return False

    clean_origin = origin.strip()
    try:
        if "://" in clean_origin:
            parsed = urlparse(clean_origin)
            host = parsed.hostname or ""
        else:
            parsed = urlparse(f"http://{clean_origin}")
            host = parsed.hostname or clean_origin.split(":")[0].strip()
    except Exception:
        host = clean_origin.split(":")[0].strip()

    host = host.lower().strip()
    if not host:
        return False

    # Bypass localhost and loopback interfaces
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        return True

    clean_tenant = (tenant_id or "nepal_ai_corp").strip()

    allowed_domains: List[str] = []
    try:
        from online.db.pool import acquire_connection
        async with acquire_connection() as conn:
            has_tenants = await conn.fetchval(
                "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name = 'tenants');"
            )
            if has_tenants:
                row = await conn.fetchval(
                    "SELECT custom_knobs FROM tenants WHERE tenant_id = $1;",
                    clean_tenant,
                )
                if row:
                    knobs = json.loads(row) if isinstance(row, str) else row
                    if isinstance(knobs, dict):
                        raw_domains = knobs.get("allowed_domains", [])
                        if isinstance(raw_domains, list):
                            allowed_domains = [str(d).strip() for d in raw_domains if d]
                        elif isinstance(raw_domains, str):
                            allowed_domains = [d.strip() for d in raw_domains.split(",") if d.strip()]
    except Exception as e:
        logger.error(f"[DOMAIN WHITELIST] Failed to query allowed domains for tenant '{clean_tenant}': {e}")
        return False

    if not allowed_domains:
        return False

    for pattern in allowed_domains:
        pattern = pattern.strip().lower()
        if not pattern:
            continue
        try:
            if "://" in pattern:
                pat_host = urlparse(pattern).hostname or ""
            else:
                pat_host = pattern.split(":")[0].strip()
        except Exception:
            pat_host = pattern

        pat_host = pat_host.lower().strip()
        if not pat_host:
            continue

        # Exact match
        if host == pat_host:
            return True

        # Wildcard subdomain match (*.example.com or .example.com)
        if pat_host.startswith("*."):
            base_domain = pat_host[2:]
            if host == base_domain or host.endswith("." + base_domain):
                return True
        elif pat_host.startswith("."):
            base_domain = pat_host[1:]
            if host == base_domain or host.endswith("." + base_domain):
                return True

    return False

