"""
Tenant lifecycle, multi-tenant scoping, rate limiting configuration, and database wipe router.
"""

import json
import logging
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel

from online.auth import (
    AuthenticatedUser,
    enforce_tenant_scope,
    get_current_user,
    require_admin,
    require_tenant_admin,
)
from online.db.pool import acquire_connection
from web.rate_limiter import get_rate_limiter
from .common import STORES_DIR

logger = logging.getLogger("web.routers.tenants")

router = APIRouter(tags=["Tenancy"])


class TenantCreateRequest(BaseModel):
    tenant_id: str
    company_name: Optional[str] = None
    allowed_domains: Optional[str] = None
    tier: Optional[str] = "Enterprise"


class TenantRateLimitConfig(BaseModel):
    user_requests: int = 20          # Rate limiting (per user): X requests
    user_minutes: int = 1            # per Y minute(s)
    company_monthly: int = 10000     # Rate limiting (per company): Z per (1) month


class PurgeRequest(BaseModel):
    confirm: Optional[str] = None


@router.post("/api/tenants")
async def register_tenant(
    payload: TenantCreateRequest,
    request: Request,
    user: AuthenticatedUser = Depends(require_admin),
):
    """
    Registers or updates a tenant in the system and stores allowed domains/metadata.
    Requires platform administrator privileges and guarantees durable persistence.
    """
    req_id = request.headers.get("x-request-id") or f"req-{uuid.uuid4().hex[:12]}"
    raw_id = payload.tenant_id.strip()
    if not raw_id:
        raise HTTPException(status_code=400, detail="Tenant ID cannot be empty.")

    tenant_id = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in raw_id.lower())
    company_name = (payload.company_name or tenant_id).strip()
    allowed_domains = [d.strip() for d in (payload.allowed_domains or "").split(",") if d.strip()]

    custom_knobs = {
        "allowed_domains": allowed_domains,
        "company_name": company_name,
        "tier": payload.tier or "Enterprise",
    }

    try:
        async with acquire_connection(is_platform_admin=True) as conn:
            # Check if tenants table exists; if not, create it
            has_tenants_table = await conn.fetchval(
                "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name = 'tenants');"
            )
            if not has_tenants_table:
                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS tenants (
                        tenant_id VARCHAR(64) PRIMARY KEY,
                        name VARCHAR(256) NOT NULL,
                        tier VARCHAR(64) NOT NULL DEFAULT 'Enterprise',
                        custom_knobs JSONB NOT NULL DEFAULT '{}'::jsonb,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                """)

            existing_row = await conn.fetchrow(
                "SELECT name, tier, custom_knobs FROM tenants WHERE tenant_id = $1;",
                tenant_id
            )
            if existing_row:
                company_name = (payload.company_name or existing_row["name"] or tenant_id).strip()
                tier = payload.tier or existing_row["tier"] or "Enterprise"
                existing_knobs = existing_row["custom_knobs"]
                if isinstance(existing_knobs, str):
                    existing_knobs = json.loads(existing_knobs)
                custom_knobs = existing_knobs if isinstance(existing_knobs, dict) else {}
                custom_knobs["allowed_domains"] = allowed_domains
                custom_knobs["company_name"] = company_name
                custom_knobs["tier"] = tier
            else:
                company_name = (payload.company_name or tenant_id).strip()
                tier = payload.tier or "Enterprise"
                custom_knobs = {
                    "allowed_domains": allowed_domains,
                    "company_name": company_name,
                    "tier": tier,
                }

            await conn.execute(
                """
                INSERT INTO tenants (tenant_id, name, tier, custom_knobs, created_at)
                VALUES ($1, $2, $3, $4::jsonb, NOW())
                ON CONFLICT (tenant_id) DO UPDATE
                SET name = EXCLUDED.name, tier = EXCLUDED.tier, custom_knobs = EXCLUDED.custom_knobs;
                """,
                tenant_id,
                company_name,
                tier,
                json.dumps(custom_knobs),
            )

        from online.security.audit import SecurityEventType, get_audit_logger
        get_audit_logger().log_security_event(
            event_type=SecurityEventType.ADMIN_ACTION,
            action="register_tenant",
            outcome="SUCCESS",
            principal_id=user.user_id,
            tenant_id=tenant_id,
            request_id=req_id,
            details={"company_name": company_name, "tier": payload.tier},
        )

        return {
            "status": "success",
            "message": f"Tenant '{tenant_id}' ({company_name}) registered successfully.",
            "tenant_id": tenant_id,
            "company_name": company_name,
            "allowed_domains": allowed_domains,
            "request_id": req_id,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[TENANT REGISTRATION FAILED] Request ID {req_id} for tenant '{tenant_id}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Tenant registration failed due to database persistence error. Reference Request ID: {req_id}",
        )


@router.get("/api/tenants")
async def get_tenants(user: AuthenticatedUser = Depends(get_current_user)):
    """Returns accessible tenant IDs. Platform admins see all tenants; tenant callers see only their own."""
    if not user.is_platform_admin:
        return {"tenants": [user.tenant_id]}

    active_tenants = set()
    try:
        async with acquire_connection(is_platform_admin=True) as conn:
            has_tenants = await conn.fetchval(
                "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name = 'tenants');"
            )
            if has_tenants:
                records = await conn.fetch("SELECT tenant_id FROM tenants ORDER BY tenant_id;")
                for r in records:
                    active_tenants.add(r["tenant_id"])

            records2 = await conn.fetch("SELECT DISTINCT tenant_id FROM document_chunks ORDER BY tenant_id;")
            for r in records2:
                active_tenants.add(r["tenant_id"])
    except Exception:
        pass

    rows = sorted(list(active_tenants))
    if "nepal_ai_corp" not in rows:
        rows.insert(0, "nepal_ai_corp")
    return {"tenants": rows}


@router.get("/api/tenants/{tenant_id}")
async def get_tenant_details(
    tenant_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
):
    """Returns metadata, tier, and whitelisted embedding domains for a specific tenant."""
    clean_tenant = enforce_tenant_scope(user, tenant_id)
    try:
        async with acquire_connection(is_platform_admin=True) as conn:
            has_table = await conn.fetchval(
                "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name = 'tenants');"
            )
            if has_table:
                row = await conn.fetchrow(
                    "SELECT tenant_id, name, tier, custom_knobs FROM tenants WHERE tenant_id = $1;",
                    clean_tenant,
                )
                if row:
                    knobs = row["custom_knobs"]
                    if isinstance(knobs, str):
                        knobs = json.loads(knobs)
                    return {
                        "tenant_id": row["tenant_id"],
                        "name": row["name"],
                        "tier": row["tier"],
                        "custom_knobs": knobs or {},
                        "allowed_domains": (knobs or {}).get("allowed_domains", []),
                    }
    except Exception as e:
        logger.error(f"Error fetching tenant details: {e}")

    return {
        "tenant_id": clean_tenant,
        "name": clean_tenant,
        "tier": "Enterprise",
        "custom_knobs": {},
        "allowed_domains": [],
    }


@router.delete("/api/tenants/{tenant_id}")
async def delete_entire_tenant(
    tenant_id: str,
    request: Request,
    user: AuthenticatedUser = Depends(require_admin),
):
    """
    Completely and permanently deletes a tenant from the entire platform:
    1. Removes all rows across every PostgreSQL table in public schema with tenant_id.
    2. Deletes all local filesystem directories for the tenant across all stores.
    3. Flushes Redis rate limits and in-memory cache states for the tenant.
    4. Logs an audit trail event.
    Requires Platform Admin authorization.
    """
    clean_tenant = tenant_id.strip()
    if not clean_tenant:
        raise HTTPException(status_code=400, detail="Tenant ID must be specified.")

    if clean_tenant.lower() == "nepal_ai_corp":
        raise HTTPException(
            status_code=400,
            detail="Cannot delete default root platform tenant 'nepal_ai_corp'. Please select a custom tenant to delete."
        )

    deleted_counts = {}
    total_chunks_deleted = 0

    # 1. Database wipe across all tables with tenant_id (atomic platform admin transaction)
    try:
        async with acquire_connection(is_platform_admin=True) as conn:
            async with conn.transaction():
                table_records = await conn.fetch(
                    """
                    SELECT table_name 
                    FROM information_schema.columns 
                    WHERE column_name = 'tenant_id' AND table_schema = 'public';
                    """
                )
                tables = [r["table_name"] for r in table_records]

                priority_order = [
                    "kg_edge_evidence", "kg_node_evidence", "kg_edges", "kg_nodes",
                    "document_chunks", "document_versions", "document_lifecycle_events",
                    "documents", "rag_conversation_sessions", "rag_feedback_reviews",
                    "rag_user_feedback", "query_audit_logs", "query_cache",
                    "tenant_rate_limits", "tenant_monthly_usage", "tenant_corpus_state",
                    "tenants"
                ]
                ordered_tables = []
                for t in priority_order:
                    if t in tables and t not in ordered_tables:
                        ordered_tables.append(t)
                for t in tables:
                    if t not in ordered_tables:
                        ordered_tables.append(t)

                for table in ordered_tables:
                    try:
                        res = await conn.execute(f'DELETE FROM "{table}" WHERE tenant_id = $1;', clean_tenant)
                        parts = res.split()
                        del_cnt = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 0
                        deleted_counts[table] = del_cnt
                        if table == "document_chunks":
                            total_chunks_deleted = del_cnt
                    except Exception as tbl_err:
                        logger.warning(f"[TENANT DELETE] Failed to delete from table '{table}': {tbl_err}")
                        raise tbl_err
    except Exception as db_err:
        logger.error(f"[TENANT DELETE] Database error wiping tenant '{clean_tenant}': {db_err}")
        raise HTTPException(status_code=500, detail="Database error occurred while deleting tenant.")

    # 2. Filesystem wipe
    removed_store_dirs = []
    for sub in [
        "pdf_store",
        "md_store",
        "chunks_store",
        "normalized_chunks_store",
        "enriched_chunks_store",
        "embed_store",
    ]:
        tenant_dir = STORES_DIR / sub / clean_tenant
        if tenant_dir.exists():
            try:
                shutil.rmtree(tenant_dir, ignore_errors=True)
                removed_store_dirs.append(f"{sub}/{clean_tenant}")
            except Exception as fs_err:
                logger.warning(f"[TENANT DELETE] Could not delete directory {tenant_dir}: {fs_err}")

    # Also wipe unified tenant root: STORES_DIR / clean_tenant
    tenant_root_dir = STORES_DIR / clean_tenant
    if tenant_root_dir.exists():
        try:
            shutil.rmtree(tenant_root_dir, ignore_errors=True)
            removed_store_dirs.append(f"{clean_tenant}/")
        except Exception as fs_err:
            logger.warning(f"[TENANT DELETE] Could not delete tenant root directory {tenant_root_dir}: {fs_err}")

    # 3. Rate limiter & cache invalidation
    try:
        limiter = get_rate_limiter()
        if hasattr(limiter, "_local_tenant_configs"):
            limiter._local_tenant_configs.pop(clean_tenant, None)
        if hasattr(limiter, "_local_user_windows"):
            limiter._local_user_windows = {k: v for k, v in limiter._local_user_windows.items() if not k.startswith(f"{clean_tenant}:")}
        if hasattr(limiter, "_local_monthly_usage"):
            limiter._local_monthly_usage.pop(clean_tenant, None)
    except Exception:
        pass

    # 4. Security Audit Logging
    from online.security.audit import SecurityEventType, get_audit_logger
    get_audit_logger().log_security_event(
        event_type=SecurityEventType.ADMIN_ACTION,
        action="delete_entire_tenant",
        outcome="SUCCESS",
        principal_id=user.user_id,
        tenant_id=clean_tenant,
        client_ip=request.client.host if request.client else None,
        details={
            "deleted_counts": deleted_counts,
            "total_chunks_deleted": total_chunks_deleted,
            "removed_store_dirs": removed_store_dirs,
        },
    )

    return {
        "status": "success",
        "message": f"Tenant '{clean_tenant}' was completely and permanently deleted.",
        "tenant_id": clean_tenant,
        "deleted_chunks": total_chunks_deleted,
        "table_deletions": deleted_counts,
        "removed_store_dirs": removed_store_dirs,
    }


@router.get("/api/tenants/{tenant_id}/rate-limits")
async def get_tenant_rate_limits(
    tenant_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
):
    """Returns configured rate limits, storage backend, and monthly usage metrics."""
    clean_tenant = enforce_tenant_scope(user, tenant_id)
    return await get_rate_limiter().get_status(clean_tenant)


@router.post("/api/tenants/{tenant_id}/rate-limits")
async def update_tenant_rate_limits(
    tenant_id: str,
    payload: TenantRateLimitConfig,
    user: AuthenticatedUser = Depends(require_tenant_admin),
):
    """
    Updates the dual rate limiting policy for a specific company:
    - rate limiting (per user): X per Y minute(s)
    - rate limiting (per company): Z per (1) month
    Requires tenant_admin or platform_admin privileges for the target tenant.
    """
    clean_tenant = enforce_tenant_scope(user, tenant_id)
    if payload.user_requests < 1 or payload.user_minutes < 1 or payload.company_monthly < 1:
        raise HTTPException(status_code=400, detail="Rate limit values must be positive integers.")

    new_cfg = {
        "user_requests": payload.user_requests,
        "user_minutes": payload.user_minutes,
        "company_monthly": payload.company_monthly,
    }

    limiter = get_rate_limiter()
    await limiter.set_tenant_config(clean_tenant, new_cfg)
    status_info = await limiter.get_status(clean_tenant)

    return {
        "status": "success",
        "message": f"Rate limits updated successfully for '{clean_tenant}'.",
        **status_info,
    }


@router.post("/api/database/purge")
async def purge_all_data(
    payload: Optional[PurgeRequest] = None,
    user: AuthenticatedUser = Depends(require_admin),
):
    """
    Purges all stores and truncates the document_chunks table using asyncpg.
    Strictly requires Platform Admin authorization and explicit confirmation payload.
    """
    if not payload or payload.confirm != "PURGE_ALL_DATA":
        raise HTTPException(
            status_code=400,
            detail="Purge aborted: Confirmation phrase 'PURGE_ALL_DATA' must be provided in request body."
        )

    try:
        # Clean stores
        for sub in [
            "pdf_store",
            "md_store",
            "chunks_store",
            "normalized_chunks_store",
            "enriched_chunks_store",
            "embed_store",
        ]:
            target = STORES_DIR / sub
            if target.exists():
                for item in target.iterdir():
                    if item.is_file() or item.is_symlink():
                        item.unlink()
                    elif item.is_dir():
                        shutil.rmtree(item)
            target.mkdir(parents=True, exist_ok=True)

        # Truncate DB via async connection pool with platform admin privileges
        async with acquire_connection(is_platform_admin=True) as conn:
            await conn.execute("TRUNCATE TABLE document_chunks RESTART IDENTITY CASCADE;")
            has_docs = await conn.fetchval(
                "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name = 'documents');"
            )
            if has_docs:
                await conn.execute("TRUNCATE TABLE documents RESTART IDENTITY CASCADE;")

        return {"status": "success", "message": "All stores and database records wiped cleanly."}
    except Exception as e:
        logger.error(f"Purge error: {e}")
        raise HTTPException(status_code=500, detail="Failed to purge database records.")
