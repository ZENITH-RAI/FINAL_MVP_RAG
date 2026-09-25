"""
Document lifecycle, management, and state transition router.
Handles tenant document listing, single-document deletion, restore, deactivate, quarantine, and purge.
"""

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel

from online.auth import (
    AuthenticatedUser,
    Permission,
    enforce_tenant_scope,
    get_current_user,
    require_admin,
    require_permission,
)
from online.db.pool import acquire_connection
from .common import STORES_DIR, get_pgvector_store

logger = logging.getLogger("web.routers.documents")

router = APIRouter(tags=["Documents"])


class QuarantineRequest(BaseModel):
    reason: str


@router.get("/api/tenants/{tenant_id}/documents")
async def get_tenant_documents(
    tenant_id: str,
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
):
    """Returns stored documents and metadata for a specific tenant using async connection pool."""
    resolved_tenant = enforce_tenant_scope(user, tenant_id)
    req_id = request.headers.get("x-request-id") or f"req-{uuid.uuid4().hex[:12]}"
    try:
        async with acquire_connection(tenant_id=resolved_tenant) as conn:
            records = await conn.fetch(
                """
                SELECT 
                    doc_id,
                    count(*) as chunk_count,
                    min(page) as min_page,
                    max(page) as max_page,
                    min(created_at) as created_at
                FROM document_chunks
                WHERE tenant_id = $1
                GROUP BY doc_id
                ORDER BY min(created_at) DESC;
                """,
                resolved_tenant,
            )
        documents = []
        for r in records:
            d = dict(r)
            if d.get("created_at"):
                d["created_at"] = d["created_at"].strftime("%Y-%m-%d %H:%M:%S")
            documents.append(d)
        return {"tenant_id": resolved_tenant, "documents": documents, "request_id": req_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[TENANT DOCS] Error fetching documents for tenant '{resolved_tenant}' (Request ID {req_id}): {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve tenant document inventory. Reference Request ID: {req_id}",
        )


@router.delete("/api/tenants/{tenant_id}/documents/{doc_id}")
async def delete_single_document(
    tenant_id: str,
    doc_id: str,
    user: AuthenticatedUser = Depends(require_permission(Permission.CORPUS_MANAGE)),
):
    """
    Deletes a single document and its chunks for the specified tenant from both PostgreSQL
    and local store directories (pdf, md, chunks, normalized, enriched, embed).
    Requires CORPUS_MANAGE permission and strictly enforces tenant boundary ownership.
    """
    resolved_tenant = enforce_tenant_scope(user, tenant_id)
    try:
        deleted_count = 0
        async with acquire_connection(tenant_id=resolved_tenant) as conn:
            async with conn.transaction():
                res = await conn.execute(
                    "DELETE FROM document_chunks WHERE tenant_id = $1 AND doc_id = $2;",
                    resolved_tenant,
                    doc_id,
                )
                parts = res.split()
                if len(parts) == 2 and parts[1].isdigit():
                    deleted_count = int(parts[1])

                has_docs = await conn.fetchval(
                    "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name = 'documents');"
                )
                if has_docs:
                    await conn.execute("DELETE FROM documents WHERE tenant_id = $1 AND doc_id = $2;", resolved_tenant, doc_id)

                has_versions = await conn.fetchval(
                    "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name = 'document_versions');"
                )
                if has_versions:
                    await conn.execute("DELETE FROM document_versions WHERE tenant_id = $1 AND doc_id = $2;", resolved_tenant, doc_id)

                has_kg_ev = await conn.fetchval(
                    "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name = 'kg_edge_evidence');"
                )
                if has_kg_ev:
                    await conn.execute("DELETE FROM kg_edge_evidence WHERE tenant_id = $1 AND doc_id = $2;", resolved_tenant, doc_id)
                    await conn.execute("DELETE FROM kg_node_evidence WHERE tenant_id = $1 AND doc_id = $2;", resolved_tenant, doc_id)

        clean_doc_id = Path(doc_id).name.strip(". \t\r\n")
        removed_files = []
        for sub, ext in [
            ("pdf_store", ".pdf"),
            ("md_store", ".md"),
            ("chunks_store", ".json"),
            ("normalized_chunks_store", ".json"),
            ("enriched_chunks_store", ".json"),
            ("embed_store", ".json"),
        ]:
            for candidate in [
                STORES_DIR / sub / resolved_tenant / f"{clean_doc_id}{ext}",
                STORES_DIR / resolved_tenant / sub / f"{clean_doc_id}{ext}",
                STORES_DIR / sub / f"{clean_doc_id}{ext}",
            ]:
                if candidate.exists():
                    try:
                        candidate.unlink()
                        removed_files.append(f"{sub}/{candidate.name}")
                    except Exception:
                        pass

        return {
            "status": "success",
            "message": f"Document '{doc_id}' deleted successfully.",
            "tenant_id": resolved_tenant,
            "doc_id": doc_id,
            "deleted_chunks": deleted_count,
            "removed_files": removed_files,
        }
    except Exception as e:
        logger.error(f"Failed to delete document: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete document due to an internal error.")


@router.post("/api/tenants/{tenant_id}/documents/{doc_id}/restore")
async def restore_document(
    tenant_id: str,
    doc_id: str,
    request: Request,
    user: AuthenticatedUser = Depends(require_permission(Permission.CORPUS_MANAGE)),
):
    """Restores an archived or deactivated document back to READY state."""
    req_id = request.headers.get("x-request-id") or f"req-{uuid.uuid4().hex[:12]}"
    resolved_tenant = enforce_tenant_scope(user, tenant_id)
    store = get_pgvector_store()
    try:
        res = await asyncio.to_thread(store.restore_document, tenant_id=resolved_tenant, doc_id=doc_id)
        from online.security.audit import SecurityEventType, get_audit_logger
        get_audit_logger().log_security_event(
            event_type=SecurityEventType.LIFECYCLE_TRANSITION,
            action="restore_document",
            outcome="SUCCESS",
            principal_id=user.user_id,
            tenant_id=resolved_tenant,
            request_id=req_id,
            details={"doc_id": doc_id},
        )
        return {"status": "success", "result": res, "request_id": req_id}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=f"Invalid restore request: {str(ve).splitlines()[0]}")
    except Exception as e:
        logger.error(f"[LIFECYCLE] Restore document error (Request ID {req_id}): {e}")
        raise HTTPException(status_code=500, detail=f"Failed to restore document. Reference Request ID: {req_id}")


@router.post("/api/tenants/{tenant_id}/documents/{doc_id}/deactivate")
async def deactivate_document(
    tenant_id: str,
    doc_id: str,
    request: Request,
    user: AuthenticatedUser = Depends(require_permission(Permission.CORPUS_MANAGE)),
):
    """Deactivates a document so it is excluded from search queries."""
    req_id = request.headers.get("x-request-id") or f"req-{uuid.uuid4().hex[:12]}"
    resolved_tenant = enforce_tenant_scope(user, tenant_id)
    store = get_pgvector_store()
    try:
        res = await asyncio.to_thread(store.deactivate_document, tenant_id=resolved_tenant, doc_id=doc_id)
        from online.security.audit import SecurityEventType, get_audit_logger
        get_audit_logger().log_security_event(
            event_type=SecurityEventType.LIFECYCLE_TRANSITION,
            action="deactivate_document",
            outcome="SUCCESS",
            principal_id=user.user_id,
            tenant_id=resolved_tenant,
            request_id=req_id,
            details={"doc_id": doc_id},
        )
        return {"status": "success", "result": res, "request_id": req_id}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=f"Invalid deactivation request: {str(ve).splitlines()[0]}")
    except Exception as e:
        logger.error(f"[LIFECYCLE] Deactivate document error (Request ID {req_id}): {e}")
        raise HTTPException(status_code=500, detail=f"Failed to deactivate document. Reference Request ID: {req_id}")


@router.post("/api/tenants/{tenant_id}/documents/{doc_id}/quarantine")
async def quarantine_document(
    tenant_id: str,
    doc_id: str,
    payload: QuarantineRequest,
    request: Request,
    user: AuthenticatedUser = Depends(require_permission(Permission.CORPUS_MANAGE)),
):
    """Quarantines a document for security or compliance review."""
    req_id = request.headers.get("x-request-id") or f"req-{uuid.uuid4().hex[:12]}"
    resolved_tenant = enforce_tenant_scope(user, tenant_id)
    store = get_pgvector_store()
    try:
        res = await asyncio.to_thread(store.quarantine_document, tenant_id=resolved_tenant, doc_id=doc_id, reason=payload.reason)
        from online.security.audit import SecurityEventType, get_audit_logger
        get_audit_logger().log_security_event(
            event_type=SecurityEventType.LIFECYCLE_TRANSITION,
            action="quarantine_document",
            outcome="SUCCESS",
            principal_id=user.user_id,
            tenant_id=resolved_tenant,
            request_id=req_id,
            details={"doc_id": doc_id, "reason": payload.reason},
        )
        return {"status": "success", "result": res, "request_id": req_id}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=f"Invalid quarantine request: {str(ve).splitlines()[0]}")
    except Exception as e:
        logger.error(f"[LIFECYCLE] Quarantine document error (Request ID {req_id}): {e}")
        raise HTTPException(status_code=500, detail=f"Failed to quarantine document. Reference Request ID: {req_id}")


@router.post("/api/tenants/{tenant_id}/documents/{doc_id}/purge")
async def purge_document(
    tenant_id: str,
    doc_id: str,
    request: Request,
    user: AuthenticatedUser = Depends(require_admin),
):
    """Permanently purges a document and its knowledge graph evidence."""
    req_id = request.headers.get("x-request-id") or f"req-{uuid.uuid4().hex[:12]}"
    resolved_tenant = enforce_tenant_scope(user, tenant_id)
    store = get_pgvector_store()
    try:
        res = await asyncio.to_thread(store.purge_document, tenant_id=resolved_tenant, doc_id=doc_id, force=True)
        try:
            from offline.phase_kg.store import GraphStore
            kg_store = GraphStore()
            kg_res = await asyncio.to_thread(kg_store.purge_document_graph_evidence, tenant_id=resolved_tenant, doc_id=doc_id)
            if isinstance(res, dict):
                res["kg_evidence"] = kg_res
        except Exception as kg_err:
            logger.debug(f"KG purge during document purge skipped: {kg_err}")

        from online.security.audit import SecurityEventType, get_audit_logger
        get_audit_logger().log_security_event(
            event_type=SecurityEventType.ADMIN_ACTION,
            action="purge_document",
            outcome="SUCCESS",
            principal_id=user.user_id,
            tenant_id=resolved_tenant,
            request_id=req_id,
            details={"doc_id": doc_id},
        )
        return {"status": "success", "result": res, "request_id": req_id}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=f"Invalid purge request: {str(ve).splitlines()[0]}")
    except Exception as e:
        logger.error(f"[LIFECYCLE] Purge document error (Request ID {req_id}): {e}")
        raise HTTPException(status_code=500, detail=f"Failed to purge document. Reference Request ID: {req_id}")
