"""
Online query and Phase 10 generation router.
Supports /api/query, /api/phase10/query, and SSE streaming /api/phase10/stream (POST and GET).
Provides gateway proxy forwarding when PHASE10_API_URL is configured, with failover to embedded controller.
"""

import asyncio
import logging
import os
import time
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
import httpx
from pydantic import BaseModel

from online.controller.default_all_phase import get_default_config
from online.auth import AuthenticatedUser, enforce_tenant_scope, get_current_user
from phase10.api import async_phase10_pipeline_stream
from .common import PHASE10_API_URL, check_tenant_rate_limit, format_sse_event

logger = logging.getLogger("web.routers.query")

router = APIRouter(tags=["Query & Generation"])


class QueryRequest(BaseModel):
    query: str
    tenant_id: str = "nepal_ai_corp"
    session_id: Optional[str] = None
    timeout_s: Optional[float] = None
    cache_enabled: Optional[bool] = True
    bypass_cache: Optional[bool] = False


def _build_gateway_forward_headers(request: Request, resolved_tenant: str) -> Dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "X-Tenant-ID": resolved_tenant,
    }
    auth_hdr = request.headers.get("Authorization")
    if auth_hdr:
        headers["Authorization"] = auth_hdr
    elif request.cookies.get("rag_session"):
        headers["Authorization"] = f"Bearer {request.cookies['rag_session']}"
        headers["Cookie"] = f"rag_session={request.cookies['rag_session']}"
    elif request.cookies.get("session_token"):
        headers["Authorization"] = f"Bearer {request.cookies['session_token']}"
        headers["Cookie"] = f"session_token={request.cookies['session_token']}"
    elif request.headers.get("X-API-Key"):
        headers["X-API-Key"] = request.headers["X-API-Key"]
    elif os.getenv("RAG_ADMIN_API_KEY"):
        headers["X-API-Key"] = os.getenv("RAG_ADMIN_API_KEY")
    return headers


async def proxy_phase10_stream(
    target_url: str,
    method: str,
    headers: Dict[str, str],
    json_body: Optional[Dict[str, Any]] = None,
    params: Optional[Dict[str, Any]] = None,
    request: Optional[Request] = None,
    fallback_generator_factory: Optional[Callable[[], AsyncGenerator[str, None]]] = None,
) -> AsyncGenerator[str, None]:
    """Streams SSE chunks from remote Phase 10 API service back to caller with backpressure, bounded duration, and embedded fallback."""
    t_start = time.perf_counter()
    timeout_s = 120.0
    tokens_emitted = False
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            async with client.stream(method, target_url, headers=headers, json=json_body, params=params) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    err_msg = body.decode("utf-8", errors="replace")
                    logger.error("[GATEWAY] Upstream stream failed with status %s: %s", resp.status_code, err_msg)
                    if fallback_generator_factory:
                        logger.warning("[GATEWAY] Falling back to embedded streaming pipeline after upstream status %s.", resp.status_code)
                        async for chunk in fallback_generator_factory():
                            yield chunk
                        return
                    yield format_sse_event("error", {
                        "status": "failed",
                        "error_type": "upstream_unavailable",
                        "error": "The upstream search service is temporarily unavailable. Please retry shortly.",
                        "tokens_emitted": 0,
                        "fallback_available": True,
                    })
                    return
                async for chunk in resp.aiter_text():
                    if "event: token" in chunk:
                        tokens_emitted = True
                    if request and await request.is_disconnected():
                        logger.info("[GATEWAY] Client disconnected during SSE proxy streaming. Aborting upstream connection.")
                        break
                    if time.perf_counter() - t_start > timeout_s:
                        logger.warning("[GATEWAY] Upstream streaming bounded duration exceeded (%ss). Aborting.", timeout_s)
                        if not tokens_emitted:
                            yield format_sse_event("error", {
                                "status": "timeout",
                                "error_type": "total_request_timeout",
                                "error": "Streaming response exceeded maximum allowed duration.",
                                "tokens_emitted": 0,
                                "fallback_available": True,
                            })
                        else:
                            yield format_sse_event("error", {
                                "status": "degraded_stream_interrupted",
                                "error_type": "total_request_timeout",
                                "error": "Streaming generation interrupted due to timeout.",
                                "partial": True,
                            })
                        break
                    yield chunk
    except asyncio.CancelledError:
        logger.info("[GATEWAY] Stream task cancelled due to client disconnect.")
        raise
    except Exception as exc:
        logger.error("[GATEWAY] Upstream stream connection error: %s", exc)
        if not tokens_emitted and fallback_generator_factory:
            logger.warning("[GATEWAY] Falling back to embedded streaming pipeline after upstream connection error: %s", exc)
            try:
                async for chunk in fallback_generator_factory():
                    yield chunk
                return
            except Exception as fb_exc:
                logger.error("[GATEWAY] Embedded fallback streaming failed: %s", fb_exc)
        if not tokens_emitted:
            yield format_sse_event("error", {
                "status": "failed",
                "error_type": "gateway_upstream_failed",
                "error": "Gateway upstream connection failed. Please retry your query.",
                "tokens_emitted": 0,
                "fallback_available": True,
            })
        else:
            yield format_sse_event("error", {
                "status": "degraded_stream_interrupted",
                "error_type": "gateway_upstream_failed",
                "error": "Streaming response interrupted due to upstream gateway connection drop.",
                "partial": True,
            })


@router.post("/api/query")
@router.post("/api/phase10/query")
async def execute_rag_query(
    payload: QueryRequest,
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
):
    """
    Executes question answering through Phases 7, 8, 9, 10 strictly scoped to tenant_id.
    Enforces dual rate limits (per user & per company) before pipeline execution.
    When PHASE10_API_URL is configured, acts as an API gateway and forwards to the Phase 10 backend.
    Produces identical canonical schema to /api/phase10/query.
    """
    cleaned_query = payload.query.strip()
    if not cleaned_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    resolved_tenant = enforce_tenant_scope(user, payload.tenant_id, request=request)
    payload.tenant_id = resolved_tenant

    # Enforce Rate Limiting
    await check_tenant_rate_limit(request, resolved_tenant, user=user)

    # 1. Gateway Forwarding Mode (if remote Phase 10 API is configured)
    if PHASE10_API_URL:
        target_url = f"{PHASE10_API_URL}/api/phase10/query"
        forward_headers = _build_gateway_forward_headers(request, resolved_tenant)

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    target_url,
                    headers=forward_headers,
                    json=payload.model_dump(),
                )
                if resp.status_code == 200:
                    return resp.json()
                logger.error("[GATEWAY] Upstream query returned status %s: %s", resp.status_code, resp.text)
                raise HTTPException(status_code=resp.status_code, detail="Upstream query processing failed.")
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning("[GATEWAY] Upstream query unavailable at %s (%s). Falling back to embedded controller.", target_url, exc)

    # 2. Embedded Execution Mode (Local / Standalone / Gateway Fallback)
    controller = get_default_config()
    store = None
    try:
        from online.phase10.api import get_session_store
        store = get_session_store()
    except Exception:
        pass

    session = controller.create_session(
        tenant_id=resolved_tenant,
        principal_id=user.principal_id,
        session_id=payload.session_id,
        session_store=store,
    )

    # Execute full query
    resp = await asyncio.to_thread(
        session.chat,
        message=cleaned_query,
        tenant_id=resolved_tenant,
        principal_id=user.principal_id,
        cache_enabled=payload.cache_enabled if payload.cache_enabled is not None else True,
        bypass_cache=payload.bypass_cache if payload.bypass_cache is not None else False,
    )

    # Return structured details for frontend visualizer matching canonical RAGResponseBundle
    citations_data = [
        {
            "evidence_id": getattr(c, "evidence_id", f"EV-{idx+1}"),
            "doc_id": c.doc_id,
            "doc_name": getattr(c, "doc_name", None) or getattr(c, "document_name", None) or c.doc_id,
            "document_name": getattr(c, "document_name", None) or getattr(c, "doc_name", None) or c.doc_id,
            "chunk_id": getattr(c, "chunk_id", None),
            "page": c.page,
            "section": c.section or "General",
            "quoted_excerpt": getattr(c, "quoted_excerpt", c.quoted_snippet),
            "quoted_snippet": c.quoted_snippet,
            "is_verified": getattr(c, "is_verified", True),
            "verification_state": getattr(c, "verification_state", "verified" if getattr(c, "is_verified", True) else "unverified"),
        }
        for idx, c in enumerate(resp.citations)
    ]

    retrieved_chunks_data = [
        {
            "evidence_id": c.get("evidence_id") or f"EV-{idx+1}",
            "chunk_id": c.get("chunk_id", ""),
            "doc_id": c.get("doc_id", ""),
            "doc_name": c.get("doc_name") or c.get("document_name") or c.get("doc_id", ""),
            "document_name": c.get("document_name") or c.get("doc_name") or c.get("doc_id", ""),
            "page": c.get("page"),
            "section": c.get("section", ""),
            "text": c.get("text", "") or (citations_data[idx]["quoted_snippet"] if idx < len(citations_data) else ""),
            "rerank_score": round(float(c.get("rerank_score", 0.0)), 4) if c.get("rerank_score") is not None else 0.0,
        }
        for idx, c in enumerate(getattr(resp, "retrieved_chunks", []) or [])
    ]

    telem_dict = resp.telemetry.__dict__.copy() if hasattr(resp.telemetry, "__dict__") else {}
    if "retrieval_count" not in telem_dict or not telem_dict["retrieval_count"]:
        telem_dict["retrieval_count"] = (
            getattr(resp.telemetry, "retained_candidate_count", 0)
            or getattr(resp.telemetry, "final_admitted_candidate_count", 0)
            or len(retrieved_chunks_data)
            or len(citations_data)
        )

    eval_data = (
        resp.evaluation.model_dump()
        if hasattr(resp.evaluation, "model_dump")
        else (resp.evaluation.__dict__ if hasattr(resp.evaluation, "__dict__") else {})
    )

    grounding_data = (
        resp.grounding.model_dump()
        if hasattr(resp.grounding, "model_dump")
        else (resp.grounding.__dict__ if hasattr(resp.grounding, "__dict__") else getattr(resp, "grounding", {}))
    )

    return {
        "answer": resp.answer,
        "is_refusal": resp.is_refusal,
        "response_class": getattr(resp, "response_class", "grounded_answer"),
        "citations": citations_data,
        "retrieved_chunks": retrieved_chunks_data,
        "grounding": grounding_data,
        "telemetry": telem_dict,
        "evaluation": eval_data,
        "session_id": getattr(resp, "session_id", None) or payload.session_id,
        "turn_index": getattr(resp, "turn_index", None),
        "session_stale": getattr(resp, "session_stale", False),
        "tenant_id": resolved_tenant,
    }


@router.post("/api/phase10/stream")
async def api_phase10_stream_post(
    payload: QueryRequest,
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
):
    """
    Direct asynchronous streaming endpoint for Phase 10 Grounded Generation.
    When PHASE10_API_URL is configured, proxies stream through remote Phase 10 backend.
    Otherwise executes embedded Phase 7-10 pipeline directly.
    """
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    resolved_tenant = enforce_tenant_scope(user, payload.tenant_id, request=request)
    payload.tenant_id = resolved_tenant

    # Enforce Rate Limiting
    await check_tenant_rate_limit(request, resolved_tenant, user=user)

    if PHASE10_API_URL:
        target_url = f"{PHASE10_API_URL}/api/phase10/stream"
        forward_headers = _build_gateway_forward_headers(request, resolved_tenant)

        return StreamingResponse(
            proxy_phase10_stream(
                target_url,
                method="POST",
                headers=forward_headers,
                json_body=payload.model_dump(),
                request=request,
                fallback_generator_factory=lambda: async_phase10_pipeline_stream(
                    query=payload.query.strip(),
                    tenant_id=resolved_tenant,
                    request=request,
                    session_id=payload.session_id,
                    principal_id=user.principal_id,
                ),
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-store, private",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return StreamingResponse(
        async_phase10_pipeline_stream(
            query=payload.query.strip(),
            tenant_id=resolved_tenant,
            request=request,
            session_id=payload.session_id,
            principal_id=user.principal_id,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, private",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/api/phase10/stream")
async def api_phase10_stream_get(
    request: Request,
    query: str = Query(..., description="User question"),
    tenant_id: str = Query("nepal_ai_corp", description="Tenant ID"),
    session_id: Optional[str] = Query(None, description="Optional active session ID"),
    user: AuthenticatedUser = Depends(get_current_user),
):
    """
    Direct GET streaming endpoint for Phase 10 Grounded Generation.
    Supports both gateway forwarding and embedded streaming with rate-limiting.
    """
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    resolved_tenant = enforce_tenant_scope(user, tenant_id, request=request)

    # Enforce Rate Limiting
    await check_tenant_rate_limit(request, resolved_tenant, user=user)

    if PHASE10_API_URL:
        target_url = f"{PHASE10_API_URL}/api/phase10/stream"
        forward_headers = _build_gateway_forward_headers(request, resolved_tenant)
        params_dict = {"query": query.strip(), "tenant_id": resolved_tenant}
        if session_id:
            params_dict["session_id"] = session_id

        return StreamingResponse(
            proxy_phase10_stream(
                target_url,
                method="GET",
                headers=forward_headers,
                params=params_dict,
                request=request,
                fallback_generator_factory=lambda: async_phase10_pipeline_stream(
                    query=query.strip(),
                    tenant_id=resolved_tenant,
                    request=request,
                    session_id=session_id,
                    principal_id=user.principal_id,
                ),
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-store, private",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return StreamingResponse(
        async_phase10_pipeline_stream(
            query=query.strip(),
            tenant_id=resolved_tenant,
            request=request,
            session_id=session_id,
            principal_id=user.principal_id,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, private",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
