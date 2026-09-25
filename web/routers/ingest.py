"""
Document ingestion router.
Handles real-time SSE streaming ingestion (/api/ingest/stream) and durable background jobs (/api/ingest/jobs).
"""

import asyncio
import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import secrets
import shutil
import sys
import time
from typing import Any, AsyncGenerator, Dict, Generator, List, Optional, Tuple

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import StreamingResponse

from core.jobs import IngestionJob, JobStage, JobStatus, get_job_manager
from core.lifecycle import DocumentState, validate_state_transition
from core.upload_guards import (
    MalwareDetectedError,
    ParserResourceTimeoutError,
    UploadSecurityError,
    run_parser_with_timeout,
    scan_file_security,
    validate_pdf_upload,
)
from online.controller.default_all_phase import get_default_config
from online.auth import (
    AuthenticatedUser,
    Permission,
    enforce_tenant_scope,
    get_current_user,
    require_admin,
)
from .common import (
    MAX_UPLOAD_SIZE_BYTES,
    MAX_UPLOAD_SIZE_MB,
    PDF_MAGIC_BYTES,
    STORES_DIR,
    format_sse_event,
    get_cache_manager,
    load_offline_modules,
    sanitize_filename,
)

logger = logging.getLogger("web.routers.ingest")

def _get_max_upload_size() -> int:
    app_module = sys.modules.get("web.app")
    if app_module and hasattr(app_module, "MAX_UPLOAD_SIZE_BYTES"):
        return getattr(app_module, "MAX_UPLOAD_SIZE_BYTES")
    import web.routers.common as common
    return getattr(common, "MAX_UPLOAD_SIZE_BYTES", 50 * 1024 * 1024)


def _get_max_upload_size_mb() -> float:
    return round(_get_max_upload_size() / (1024 * 1024), 1)


router = APIRouter(tags=["Ingestion"])

@router.post("/api/ingest/stream")
async def stream_ingest_pipeline(
    request: Request,
    file: UploadFile = File(...),
    tenant_id: str = Form("nepal_ai_corp"),
    fast_ingest: bool = Form(True),
    skip_normalization: bool = Form(True),
    overwrite: bool = Form(False),
    user: AuthenticatedUser = Depends(get_current_user),
):
    """
    Executes the Offline Pipeline with real-time Server-Sent Events (SSE).
    Streams live status, heartbeats, previews, and metrics for Phases 1, 2, 2.5, 3, 5, and 6.
    Hardened with:
    - Tenant boundary scoping
    - RBAC: requires Permission.INGEST
    - Path traversal defense & filename sanitization
    - File size limits (MAX_UPLOAD_SIZE_MB)
    - Magic byte MIME type verification (%PDF-)
    - Tenant-partitioned filesystem storage
    - Client disconnect detection & resource cleanup
    """
    if not user.has_permission(Permission.INGEST):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Ingestion privileges ('ingest') required for document upload.",
        )
    resolved_tenant = enforce_tenant_scope(user, tenant_id)

    # 1. Sanitize filename & defeat path traversal
    clean_filename = sanitize_filename(file.filename or "")

    # 2. Partition storage by tenant (standardized to stores/<tenant_id>/pdf_store/)
    try:
        from core.storage import get_storage_manager
        tenant_pdf_dir = get_storage_manager().get_store_dir(resolved_tenant, "pdf_store")
    except Exception:
        tenant_pdf_dir = STORES_DIR / resolved_tenant / "pdf_store"
    tenant_pdf_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = tenant_pdf_dir / clean_filename

    # 3. Stream chunks directly to temporary file on disk while updating SHA-256 incrementally
    max_upload_bytes = _get_max_upload_size()
    max_upload_mb = _get_max_upload_size_mb()
    temp_path = tenant_pdf_dir / f".tmp_{secrets.token_hex(8)}_{clean_filename}"
    total_bytes = 0
    first_chunk = True
    sha256 = hashlib.sha256()
    upload_success = False

    try:
        with open(temp_path, "wb") as f:
            while True:
                chunk = await file.read(64 * 1024)  # 64 KB chunks
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_upload_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"File exceeds maximum allowed upload size of {max_upload_mb} MB.",
                    )
                if first_chunk:
                    validate_pdf_upload(chunk, total_bytes, max_upload_bytes)
                    first_chunk = False
                sha256.update(chunk)
                f.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty (0 bytes).")

        # In-depth security scan (malware signatures & malicious PDF objects) directly from disk
        is_safe, scan_details = scan_file_security(temp_path, clean_filename)
        if not is_safe:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File rejected by security scanner: {scan_details}",
            )

        # Atomically move temporary file to final target path
        temp_path.replace(pdf_path)
        upload_success = True

        # Mirror PDF to legacy location (stores/pdf_store/<tenant_id>/) for backward compatibility
        try:
            legacy_pdf_dir = STORES_DIR / "pdf_store" / resolved_tenant
            legacy_pdf_dir.mkdir(parents=True, exist_ok=True)
            legacy_pdf = legacy_pdf_dir / clean_filename
            if legacy_pdf.resolve() != pdf_path.resolve():
                shutil.copy2(pdf_path, legacy_pdf)
        except Exception:
            pass

    except HTTPException:
        raise
    except UploadSecurityError as use:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(use))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Upload processing failed: {e}")
    finally:
        # Deterministically clean up temporary files
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass
        # Clean up target path if upload was not successful
        if not upload_success and pdf_path.exists():
            try:
                pdf_path.unlink()
            except Exception:
                pass

    content_hash = sha256.hexdigest()
    doc_stem = pdf_path.stem
    version_id = f"v_{content_hash[:16]}"
    ingestion_run_id = f"run_{secrets.token_hex(6)}"

    # 4. Register durable ingestion job in PostgreSQL
    job_mgr = await get_job_manager()
    job = await job_mgr.create_job(
        tenant_id=resolved_tenant,
        doc_id=doc_stem,
        version_id=version_id,
        created_by=user.username,
        source_filename=clean_filename,
        file_size_bytes=total_bytes,
        content_hash=content_hash,
    )
    job_id = job.job_id

    # Prepare tenant-partitioned intermediate stores
    md_dir = STORES_DIR / "md_store" / resolved_tenant
    chunks_dir = STORES_DIR / "chunks_store" / resolved_tenant
    norm_dir = STORES_DIR / "normalized_chunks_store" / resolved_tenant
    enriched_dir = STORES_DIR / "enriched_chunks_store" / resolved_tenant
    embed_dir = STORES_DIR / "embed_store" / resolved_tenant

    md_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    norm_dir.mkdir(parents=True, exist_ok=True)
    enriched_dir.mkdir(parents=True, exist_ok=True)
    embed_dir.mkdir(parents=True, exist_ok=True)

    async def event_stream() -> Generator[str, None, None]:
        def sse(event: str, data: Dict[str, Any]) -> str:
            return format_sse_event(event, data)

        is_client_disconnected = False

        async def run_with_heartbeat(task: asyncio.Task, phase_num: float, phase_title: str):
            nonlocal is_client_disconnected
            stage_t0 = time.perf_counter()
            while True:
                if await request.is_disconnected():
                    logger.info("[INGEST] Client disconnected during heartbeat in phase %s (%s). Cancelling task.", phase_num, phase_title)
                    is_client_disconnected = True
                    task.cancel()
                    break
                done, _ = await asyncio.wait({task}, timeout=1.5)
                if task in done:
                    break
                elapsed = time.perf_counter() - stage_t0
                yield sse("phase_progress", {
                    "job_id": job_id,
                    "phase": phase_num,
                    "title": phase_title,
                    "elapsed": round(elapsed, 1),
                    "message": f"{phase_title} running ({round(elapsed, 1)}s elapsed)...",
                })

        total_t0 = time.perf_counter()
        current_phase: float = 1
        p1, p2, p4, p3, p5, p6 = load_offline_modules()
        store_cls = getattr(p6, "PgVectorStore", None) or getattr(getattr(p6, "store", None), "PgVectorStore", None)
        init_db_fn = getattr(p6, "init_db", None) or getattr(getattr(p6, "database", None), "init_db", None)
        db_cfg_cls = getattr(p6, "DatabaseConfig", None) or getattr(getattr(p6, "config", None), "DatabaseConfig", None)
        db_cfg = db_cfg_cls.from_env()
        store = store_cls(config=db_cfg)

        yield sse("init", {
            "job_id": job_id,
            "filename": clean_filename,
            "doc_id": doc_stem,
            "tenant_id": resolved_tenant,
            "version_id": version_id,
            "content_hash": content_hash,
            "fast_ingest": fast_ingest,
            "skip_normalization": skip_normalization,
            "overwrite": overwrite,
        })
        await asyncio.sleep(0.05)

        try:
            # =================================================================
            # PHASE 1: INGESTION & DOCUMENT PARSING (TIMEOUT BOUNDED)
            # =================================================================
            current_phase = 1
            await job_mgr.update_progress(
                job_id, JobStage.PARSING, 10,
                metrics={"phase": 1, "filename": clean_filename}
            )
            yield sse("phase_start", {
                "job_id": job_id,
                "phase": 1,
                "title": "Phase 1: Ingestion & Document Parsing",
                "message": f"Parsing layout and text (Fast Mode: {fast_ingest})...",
            })
            await asyncio.sleep(0.05)

            md_path = md_dir / f"{doc_stem}.md"
            t0 = time.perf_counter()

            if md_path.exists() and not overwrite:
                md_text = md_path.read_text(encoding="utf-8")
                lat1 = time.perf_counter() - t0
                is_cached = True
            else:
                cfg1 = p1.IngestionConfig(
                    enable_ocr=not fast_ingest,
                    enable_diagram_enrichment=not fast_ingest,
                    enable_formula_vision=not fast_ingest,
                )
                images_dir = md_dir / "images"
                images_dir.mkdir(parents=True, exist_ok=True)
                task1 = asyncio.create_task(
                    run_parser_with_timeout(
                        p1.ingestion, str(pdf_path), config=cfg1, image_output_dir=images_dir, timeout_seconds=120.0
                    )
                )
                async for p_msg in run_with_heartbeat(task1, 1, "Phase 1: Ingestion"):
                    yield p_msg
                md_text = await task1
                lat1 = time.perf_counter() - t0
                is_cached = False
                md_path.write_text(md_text, encoding="utf-8")

            await job_mgr.update_progress(
                job_id, JobStage.PARSING, 25,
                metrics={"phase": 1, "char_count": len(md_text), "elapsed": round(lat1, 2)}
            )
            yield sse("phase_done", {
                "job_id": job_id,
                "phase": 1,
                "title": "Phase 1: Ingestion & Document Parsing",
                "elapsed": round(lat1, 2),
                "char_count": len(md_text),
                "is_cached": is_cached,
                "preview": md_text[:600] + ("..." if len(md_text) > 600 else ""),
            })
            await asyncio.sleep(0.05)

            # =================================================================
            # PHASE 2: CHUNKING
            # =================================================================
            current_phase = 2
            await job_mgr.update_progress(
                job_id, JobStage.CHUNKING, 35,
                metrics={"phase": 2}
            )
            yield sse("phase_start", {
                "job_id": job_id,
                "phase": 2,
                "title": "Phase 2: Semantic Markdown Chunking",
                "message": "Traversing AST tree, preserving tables & attaching heading breadcrumbs...",
            })
            await asyncio.sleep(0.05)

            t0 = time.perf_counter()
            cfg2 = p2.ChunkingConfig()
            task2 = asyncio.create_task(asyncio.to_thread(p2.chunk, md_text, config=cfg2))
            async for p_msg in run_with_heartbeat(task2, 2, "Phase 2: Semantic Chunking"):
                yield p_msg
            chunks = await task2
            lat2 = time.perf_counter() - t0

            chunks_json = chunks_dir / f"{doc_stem}.json"
            with open(chunks_json, "w", encoding="utf-8") as f:
                json.dump(chunks, f, indent=2, ensure_ascii=False)

            await job_mgr.update_progress(
                job_id, JobStage.CHUNKING, 45,
                metrics={"phase": 2, "chunk_count": len(chunks), "elapsed": round(lat2, 2)}
            )
            yield sse("phase_done", {
                "job_id": job_id,
                "phase": 2,
                "title": "Phase 2: Semantic Markdown Chunking",
                "elapsed": round(lat2, 2),
                "chunks_count": len(chunks),
                "sample_chunks": [
                    {"index": i + 1, "preview": c[:250] + ("..." if len(c) > 250 else "")}
                    for i, c in enumerate(chunks[:3])
                ],
            })
            await asyncio.sleep(0.05)

            # =================================================================
            # PHASE 2.5: SEMANTIC NORMALIZATION
            # =================================================================
            current_phase = 2.5
            await job_mgr.update_progress(
                job_id, JobStage.NORMALIZING, 50,
                metrics={"phase": 2.5, "skipped": skip_normalization}
            )
            if skip_normalization:
                norm_chunks = chunks
                yield sse("phase_done", {
                    "job_id": job_id,
                    "phase": 2.5,
                    "title": "Phase 2.5: Semantic Normalization",
                    "status": "skipped",
                    "message": "Skipped via --skip-normalization (Directly using raw chunks to conserve quota & latency).",
                })
            else:
                yield sse("phase_start", {
                    "job_id": job_id,
                    "phase": 2.5,
                    "title": "Phase 2.5: Semantic Normalization",
                    "message": f"Normalizing {len(chunks)} chunks with Gemini to clean OCR artifacts...",
                })
                await asyncio.sleep(0.05)

                t0 = time.perf_counter()
                cfg4 = p4.NormalizationConfig()
                task4 = asyncio.create_task(asyncio.to_thread(p4.normalize_chunks, chunks, config=cfg4))
                async for p_msg in run_with_heartbeat(task4, 2.5, "Phase 2.5: Normalization"):
                    yield p_msg
                norm_chunks = await task4
                lat4 = time.perf_counter() - t0

                norm_json = norm_dir / f"{doc_stem}.json"
                with open(norm_json, "w", encoding="utf-8") as f:
                    json.dump(norm_chunks, f, indent=2, ensure_ascii=False)

                yield sse("phase_done", {
                    "job_id": job_id,
                    "phase": 2.5,
                    "title": "Phase 2.5: Semantic Normalization",
                    "elapsed": round(lat4, 2),
                    "chunks_count": len(norm_chunks),
                })
            await asyncio.sleep(0.05)

            # =================================================================
            # PHASE 3: METADATA ENRICHMENT WITH PROVENANCE
            # =================================================================
            current_phase = 3
            await job_mgr.update_progress(
                job_id, JobStage.ENRICHING, 60,
                metrics={"phase": 3}
            )
            yield sse("phase_start", {
                "job_id": job_id,
                "phase": 3,
                "title": "Phase 3: Metadata Enrichment",
                "message": "Attaching token counts, page spans, table metadata & neighbor pointers...",
            })
            await asyncio.sleep(0.05)

            t0 = time.perf_counter()
            doc_meta = {
                "doc_id": doc_stem,
                "source": clean_filename,
                "tenant_id": resolved_tenant,
                "version_id": version_id,
                "content_hash": content_hash,
                "ingestion_run_id": ingestion_run_id,
            }
            task3 = asyncio.create_task(asyncio.to_thread(p3.add_metadata, norm_chunks, doc_metadata=doc_meta))
            async for p_msg in run_with_heartbeat(task3, 3, "Phase 3: Metadata Enrichment"):
                yield p_msg
            enriched = await task3
            lat3 = time.perf_counter() - t0

            enriched_json = enriched_dir / f"{doc_stem}.json"
            with open(enriched_json, "w", encoding="utf-8") as f:
                json.dump(enriched, f, indent=2, ensure_ascii=False)

            total_tokens = sum(item["metadata"].get("token_count", 0) for item in enriched)
            await job_mgr.update_progress(
                job_id, JobStage.ENRICHING, 75,
                metrics={"phase": 3, "chunk_count": len(enriched), "total_tokens": total_tokens}
            )
            yield sse("phase_done", {
                "job_id": job_id,
                "phase": 3,
                "title": "Phase 3: Metadata Enrichment",
                "elapsed": round(lat3, 2),
                "count": len(enriched),
                "total_tokens": total_tokens,
                "sample_metadata": enriched[0]["metadata"] if enriched else {},
            })
            await asyncio.sleep(0.05)

            # =================================================================
            # PHASE 5: VECTOR EMBEDDING
            # =================================================================
            current_phase = 5
            await job_mgr.update_progress(
                job_id, JobStage.EMBEDDING, 80,
                metrics={"phase": 5}
            )
            yield sse("phase_start", {
                "job_id": job_id,
                "phase": 5,
                "title": "Phase 5: Vector Embedding",
                "message": f"Generating 768-dim embeddings via Google Gemini (gemini-embedding-001)...",
            })
            await asyncio.sleep(0.05)

            t0 = time.perf_counter()
            cfg5 = p5.EmbeddingConfig()
            task5 = asyncio.create_task(asyncio.to_thread(p5.embed_chunks, enriched, config=cfg5))
            async for p_msg in run_with_heartbeat(task5, 5, "Phase 5: Vector Embedding"):
                yield p_msg
            embedded = await task5
            lat5 = time.perf_counter() - t0

            embed_json = embed_dir / f"{doc_stem}.json"
            with open(embed_json, "w", encoding="utf-8") as f:
                json.dump(embedded, f, indent=2, ensure_ascii=False)

            await job_mgr.update_progress(
                job_id, JobStage.EMBEDDING, 90,
                metrics={"phase": 5, "embedded_count": len(embedded), "elapsed": round(lat5, 2)}
            )
            yield sse("phase_done", {
                "job_id": job_id,
                "phase": 5,
                "title": "Phase 5: Vector Embedding",
                "elapsed": round(lat5, 2),
                "count": len(embedded),
                "dimension": 768,
                "model": cfg5.model_name,
            })
            await asyncio.sleep(0.05)

            # =================================================================
            # PHASE 6: POSTGRESQL ATOMIC TWO-PHASE VERSION SWAP
            # =================================================================
            current_phase = 6
            await job_mgr.update_progress(
                job_id, JobStage.INDEXING, 95,
                metrics={"phase": 6}
            )
            yield sse("phase_start", {
                "job_id": job_id,
                "phase": 6,
                "title": "Phase 6: PostgreSQL Storage & Atomic Swap",
                "message": f"Staging {len(embedded)} vectors and executing zero-stale-chunk atomic swap...",
            })
            await asyncio.sleep(0.05)

            try:
                schema_path = OFFLINE_DIR / "phase6_storage" / "schema.sql"
                await asyncio.to_thread(init_db_fn, config=db_cfg, schema_file=schema_path)
            except Exception:
                pass

            t0 = time.perf_counter()
            task6 = asyncio.create_task(
                asyncio.to_thread(
                    store.atomic_ingest_document,
                    chunks=embedded,
                    tenant_id=resolved_tenant,
                    doc_id=doc_stem,
                    version_id=version_id,
                    content_hash=content_hash,
                    source_filename=clean_filename,
                    ingestion_run_id=ingestion_run_id,
                    embedding_model=getattr(cfg5, "model_name", "models/gemini-embedding-001"),
                    embedding_dimension=768,
                )
            )
            async for p_msg in run_with_heartbeat(task6, 6, "Phase 6: Vector Storage"):
                yield p_msg
            swap_result = await task6
            lat6 = time.perf_counter() - t0
            inserted_count = swap_result.get("activated_chunks", len(embedded))

            yield sse("phase_done", {
                "job_id": job_id,
                "phase": 6,
                "title": "Phase 6: PostgreSQL Storage & Indexing",
                "elapsed": round(lat6, 2),
                "inserted_count": inserted_count,
                "tenant_id": resolved_tenant,
                "version_id": version_id,
                "corpus_version": swap_result.get("corpus_version"),
                "table": "document_chunks",
                "indexes": ["HNSW (Cosine)", "GIN (metadata)", "GIN (Full-Text Search)"],
            })
            await asyncio.sleep(0.05)

            # Invalidate tenant semantic cache so newly indexed documents are immediately retrievable
            try:
                ctrl = get_default_config()
                sess = ctrl.create_session(tenant_id=resolved_tenant)
                if hasattr(sess, "_cache_manager") and sess._cache_manager:
                    if hasattr(sess._cache_manager, "invalidate_tenant"):
                        sess._cache_manager.invalidate_tenant(resolved_tenant)
                    elif hasattr(sess._cache_manager, "invalidate_all"):
                        sess._cache_manager.invalidate_all()
            except Exception as c_err:
                logger.warning("[INGEST STREAM] Cache invalidation notice: %s", c_err)

            # =================================================================
            # PIPELINE COMPLETED
            # =================================================================
            total_elapsed = time.perf_counter() - total_t0
            await job_mgr.mark_completed(
                job_id,
                metrics={
                    "total_chunks": inserted_count,
                    "corpus_version": swap_result.get("corpus_version"),
                    "total_elapsed": round(total_elapsed, 2),
                },
            )
            yield sse("complete", {
                "job_id": job_id,
                "status": "success",
                "filename": clean_filename,
                "doc_id": doc_stem,
                "tenant_id": resolved_tenant,
                "version_id": version_id,
                "total_chunks": inserted_count,
                "total_elapsed": round(total_elapsed, 2),
            })

        except Exception as err:
            logger.error("[INGEST STREAM] Error executing offline ingestion pipeline: %s", err, exc_info=True)
            # Roll back staged chunks to prevent orphaned partial versions
            try:
                await asyncio.to_thread(
                    store.rollback_staged_version,
                    tenant_id=resolved_tenant,
                    doc_id=doc_stem,
                    version_id=version_id,
                )
            except Exception as rb_err:
                logger.warning("[INGEST STREAM] Rollback of staged chunks failed: %s", rb_err)

            if is_client_disconnected:
                await job_mgr.cancel_job(job_id, reason="Client disconnected during streaming ingestion")
            else:
                await job_mgr.mark_failed(
                    job_id,
                    error_message=str(err),
                    error_details={"phase": current_phase},
                )

            yield sse("error", {
                "job_id": job_id,
                "status": "cancelled" if is_client_disconnected else "failed",
                "phase": current_phase,
                "error": "Pipeline cancelled due to client disconnect." if is_client_disconnected else "An error occurred during document ingestion processing.",
            })

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# -----------------------------------------------------------------------------
# DURABLE BACKGROUND INGESTION WORKER ROUTINE
# -----------------------------------------------------------------------------
async def execute_durable_ingestion_background(
    job_id: str,
    tenant_id: str,
    doc_id: str,
    pdf_path: Path,
    clean_filename: str,
    version_id: str,
    run_id: str,
    content_hash: str,
    fast_ingest: bool = True,
    skip_normalization: bool = True,
    overwrite: bool = False,
):
    """
    Executes the ingestion pipeline as an asynchronous background worker task.
    Provides heartbeat updates, progress tracking, parser timeout enforcement,
    and automatic two-phase commit or rollback.
    """
    job_mgr = await get_job_manager()
    total_t0 = time.perf_counter()
    p1, p2, p4, p3, p5, p6 = load_offline_modules()
    store_cls = getattr(p6, "PgVectorStore", None) or getattr(getattr(p6, "store", None), "PgVectorStore", None)
    init_db_fn = getattr(p6, "init_db", None) or getattr(getattr(p6, "database", None), "init_db", None)
    db_cfg_cls = getattr(p6, "DatabaseConfig", None) or getattr(getattr(p6, "config", None), "DatabaseConfig", None)
    db_cfg = db_cfg_cls.from_env()
    store = store_cls(config=db_cfg)

    md_dir = STORES_DIR / "md_store" / tenant_id
    chunks_dir = STORES_DIR / "chunks_store" / tenant_id
    norm_dir = STORES_DIR / "normalized_chunks_store" / tenant_id
    enriched_dir = STORES_DIR / "enriched_chunks_store" / tenant_id
    embed_dir = STORES_DIR / "embed_store" / tenant_id

    md_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    norm_dir.mkdir(parents=True, exist_ok=True)
    enriched_dir.mkdir(parents=True, exist_ok=True)
    embed_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Phase 1: Parsing
        await job_mgr.update_progress(job_id, JobStage.PARSING, 15, metrics={"stage": "parsing"})
        md_path = md_dir / f"{doc_id}.md"
        if md_path.exists() and not overwrite:
            md_text = md_path.read_text(encoding="utf-8")
        else:
            cfg1 = p1.IngestionConfig(
                enable_ocr=not fast_ingest,
                enable_diagram_enrichment=not fast_ingest,
                enable_formula_vision=not fast_ingest,
            )
            images_dir = md_dir / "images"
            images_dir.mkdir(parents=True, exist_ok=True)
            md_text = await run_parser_with_timeout(
                p1.ingestion, str(pdf_path), config=cfg1, image_output_dir=images_dir, timeout_seconds=120.0
            )
            md_path.write_text(md_text, encoding="utf-8")

        # Phase 2: Chunking
        await job_mgr.update_progress(job_id, JobStage.CHUNKING, 35, metrics={"stage": "chunking"})
        cfg2 = p2.ChunkingConfig()
        chunks = await asyncio.to_thread(p2.chunk, md_text, config=cfg2)
        chunks_json = chunks_dir / f"{doc_id}.json"
        with open(chunks_json, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)

        # Phase 2.5: Normalization
        await job_mgr.update_progress(job_id, JobStage.NORMALIZING, 50, metrics={"stage": "normalizing"})
        if skip_normalization:
            norm_chunks = chunks
        else:
            cfg4 = p4.NormalizationConfig()
            norm_chunks = await asyncio.to_thread(p4.normalize_chunks, chunks, config=cfg4)
            norm_json = norm_dir / f"{doc_id}.json"
            with open(norm_json, "w", encoding="utf-8") as f:
                json.dump(norm_chunks, f, indent=2, ensure_ascii=False)

        # Phase 3: Metadata Enrichment
        await job_mgr.update_progress(job_id, JobStage.ENRICHING, 65, metrics={"stage": "enriching"})
        doc_meta = {
            "doc_id": doc_id,
            "source": clean_filename,
            "tenant_id": tenant_id,
            "version_id": version_id,
            "content_hash": content_hash,
            "ingestion_run_id": run_id,
        }
        enriched = await asyncio.to_thread(p3.add_metadata, norm_chunks, doc_metadata=doc_meta)
        enriched_json = enriched_dir / f"{doc_id}.json"
        with open(enriched_json, "w", encoding="utf-8") as f:
            json.dump(enriched, f, indent=2, ensure_ascii=False)

        # Phase 5: Embedding
        await job_mgr.update_progress(job_id, JobStage.EMBEDDING, 80, metrics={"stage": "embedding"})
        cfg5 = p5.EmbeddingConfig()
        embedded = await asyncio.to_thread(p5.embed_chunks, enriched, config=cfg5)
        embed_json = embed_dir / f"{doc_id}.json"
        with open(embed_json, "w", encoding="utf-8") as f:
            json.dump(embedded, f, indent=2, ensure_ascii=False)

        # Phase 6: Vector Storage & Atomic Swap
        await job_mgr.update_progress(job_id, JobStage.INDEXING, 95, metrics={"stage": "indexing"})
        swap_result = await asyncio.to_thread(
            store.atomic_ingest_document,
            chunks=embedded,
            tenant_id=tenant_id,
            doc_id=doc_id,
            version_id=version_id,
            content_hash=content_hash,
            source_filename=clean_filename,
            ingestion_run_id=run_id,
            embedding_model=getattr(cfg5, "model_name", "models/gemini-embedding-001"),
            embedding_dimension=768,
        )

        total_elapsed = time.perf_counter() - total_t0
        inserted_count = swap_result.get("activated_chunks", len(embedded))

        # Invalidate tenant semantic cache so newly indexed documents are immediately retrievable
        try:
            ctrl = get_default_config()
            sess = ctrl.create_session(tenant_id=tenant_id)
            if hasattr(sess, "_cache_manager") and sess._cache_manager:
                if hasattr(sess._cache_manager, "invalidate_tenant"):
                    sess._cache_manager.invalidate_tenant(tenant_id)
                elif hasattr(sess._cache_manager, "invalidate_all"):
                    sess._cache_manager.invalidate_all()
        except Exception as c_err:
            logger.warning("[INGEST BACKGROUND] Cache invalidation notice: %s", c_err)

        await job_mgr.mark_completed(
            job_id,
            metrics={
                "total_chunks": inserted_count,
                "corpus_version": swap_result.get("corpus_version"),
                "total_elapsed": round(total_elapsed, 2),
            },
        )
        logger.info("[INGEST BACKGROUND] Job %s completed successfully in %.2fs", job_id, total_elapsed)
    except Exception as e:
        logger.error("[INGEST BACKGROUND] Job %s failed: %s", job_id, e, exc_info=True)
        try:
            await asyncio.to_thread(
                store.rollback_staged_version,
                tenant_id=tenant_id,
                doc_id=doc_id,
                version_id=version_id,
            )
        except Exception as rb_err:
            logger.warning("[INGEST BACKGROUND] Rollback failed for job %s: %s", job_id, rb_err)
        await job_mgr.mark_failed(job_id, error_message=str(e))


# -----------------------------------------------------------------------------
# DURABLE INGESTION JOB MANAGEMENT ENDPOINTS
# -----------------------------------------------------------------------------
@router.post("/api/ingest/jobs", status_code=status.HTTP_202_ACCEPTED)
async def create_ingestion_job_endpoint(
    request: Request,
    file: UploadFile = File(...),
    tenant_id: str = Form("nepal_ai_corp"),
    fast_ingest: bool = Form(True),
    skip_normalization: bool = Form(True),
    overwrite: bool = Form(False),
    user: AuthenticatedUser = Depends(get_current_user),
):
    """
    Submits a document for asynchronous, durable ingestion.
    Validates upload size and signatures, creates a job in PostgreSQL,
    and enqueues background processing.
    """
    if not user.has_permission(Permission.INGEST):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Ingestion privileges required to submit ingestion jobs.",
        )
    resolved_tenant = enforce_tenant_scope(user, tenant_id)
    clean_filename = sanitize_filename(file.filename or "")

    try:
        from core.storage import get_storage_manager
        tenant_pdf_dir = get_storage_manager().get_store_dir(resolved_tenant, "pdf_store")
    except Exception:
        tenant_pdf_dir = STORES_DIR / resolved_tenant / "pdf_store"
    tenant_pdf_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = tenant_pdf_dir / clean_filename

    # Stream chunks directly to temporary file on disk while updating SHA-256 incrementally
    max_upload_bytes = _get_max_upload_size()
    max_upload_mb = _get_max_upload_size_mb()
    temp_path = tenant_pdf_dir / f".tmp_{secrets.token_hex(8)}_{clean_filename}"
    total_bytes = 0
    first_chunk = True
    sha256 = hashlib.sha256()
    upload_success = False

    try:
        with open(temp_path, "wb") as f:
            while True:
                chunk = await file.read(64 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_upload_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"File exceeds maximum allowed upload size of {max_upload_mb} MB.",
                    )
                if first_chunk:
                    validate_pdf_upload(chunk, total_bytes, max_upload_bytes)
                    first_chunk = False
                sha256.update(chunk)
                f.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty (0 bytes).")

        # In-depth security scan (malware signatures & malicious PDF objects) directly from disk
        is_safe, scan_details = scan_file_security(temp_path, clean_filename)
        if not is_safe:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File rejected by security scanner: {scan_details}",
            )

        # Atomically move temporary file to final target path
        temp_path.replace(pdf_path)
        upload_success = True

        # Mirror PDF to legacy location (stores/pdf_store/<tenant_id>/) for backward compatibility
        try:
            legacy_pdf_dir = STORES_DIR / "pdf_store" / resolved_tenant
            legacy_pdf_dir.mkdir(parents=True, exist_ok=True)
            legacy_pdf = legacy_pdf_dir / clean_filename
            if legacy_pdf.resolve() != pdf_path.resolve():
                shutil.copy2(pdf_path, legacy_pdf)
        except Exception:
            pass

    except HTTPException:
        raise
    except UploadSecurityError as use:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(use))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Upload processing failed: {e}")
    finally:
        # Deterministically clean up temporary files
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass
        # Clean up target path if upload was not successful
        if not upload_success and pdf_path.exists():
            try:
                pdf_path.unlink()
            except Exception:
                pass

    content_hash = sha256.hexdigest()
    doc_stem = pdf_path.stem
    version_id = f"v_{content_hash[:16]}"
    run_id = f"run_{secrets.token_hex(6)}"

    job_mgr = await get_job_manager()
    job = await job_mgr.create_job(
        tenant_id=resolved_tenant,
        doc_id=doc_stem,
        version_id=version_id,
        created_by=user.username,
        source_filename=clean_filename,
        file_size_bytes=total_bytes,
        content_hash=content_hash,
    )

    # Spawn asynchronous background task
    asyncio.create_task(
        execute_durable_ingestion_background(
            job_id=job.job_id,
            tenant_id=resolved_tenant,
            doc_id=doc_stem,
            pdf_path=pdf_path,
            clean_filename=clean_filename,
            version_id=version_id,
            run_id=run_id,
            content_hash=content_hash,
            fast_ingest=fast_ingest,
            skip_normalization=skip_normalization,
            overwrite=overwrite,
        )
    )

    return {
        "job_id": job.job_id,
        "status": job.status,
        "stage": job.stage,
        "doc_id": doc_stem,
        "tenant_id": resolved_tenant,
        "version_id": version_id,
        "content_hash": content_hash,
        "source_filename": clean_filename,
        "created_at": job.created_at.isoformat() if job.created_at else None,
    }


@router.get("/api/ingest/jobs/{job_id}")
async def get_ingestion_job_status(
    job_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
):
    """Retrieves current execution status, stage, progress, and failure details for a job."""
    job_mgr = await get_job_manager()
    job = await job_mgr.get_job(job_id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job '{job_id}' not found.")

    if not user.is_platform_admin and job.tenant_id != user.tenant_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden: Cannot view jobs for another tenant.")

    return job.to_dict()


@router.get("/api/ingest/jobs")
async def list_ingestion_jobs(
    tenant_id: Optional[str] = Query(None),
    status_filter: Optional[str] = Query(None, alias="status"),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    user: AuthenticatedUser = Depends(get_current_user),
):
    """Lists ingestion jobs scoped to the caller's tenant."""
    target_tenant = enforce_tenant_scope(user, tenant_id or user.tenant_id)
    job_mgr = await get_job_manager()
    jobs = await job_mgr.list_jobs_for_tenant(
        tenant_id=target_tenant,
        status_filter=status_filter,
        limit=limit,
        offset=offset,
    )
    return {
        "tenant_id": target_tenant,
        "limit": limit,
        "offset": offset,
        "jobs": [j.to_dict() for j in jobs],
    }


@router.post("/api/ingest/jobs/{job_id}/cancel")
async def cancel_ingestion_job(
    job_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
):
    """Cancels a queued or running job and rolls back any staged document chunks."""
    if not user.has_permission(Permission.INGEST):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden: Ingestion privileges required to cancel jobs.")

    job_mgr = await get_job_manager()
    job = await job_mgr.get_job(job_id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job '{job_id}' not found.")

    if not user.is_platform_admin and job.tenant_id != user.tenant_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden: Cannot cancel jobs for another tenant.")

    # Rollback staged chunks if any
    p1, p2, p4, p3, p5, p6 = load_offline_modules()
    store_cls = getattr(p6, "PgVectorStore", None) or getattr(getattr(p6, "store", None), "PgVectorStore", None)
    db_cfg_cls = getattr(p6, "DatabaseConfig", None) or getattr(getattr(p6, "config", None), "DatabaseConfig", None)
    db_cfg = db_cfg_cls.from_env()
    store = store_cls(config=db_cfg)

    await asyncio.to_thread(
        store.rollback_staged_version,
        tenant_id=job.tenant_id,
        doc_id=job.doc_id,
        version_id=job.version_id,
    )

    cancelled = await job_mgr.cancel_job(job_id, reason=f"Cancelled by user '{user.username}'")
    return {"job_id": job_id, "cancelled": cancelled, "status": "cancelled"}


@router.post("/api/ingest/jobs/recover")
async def recover_stale_ingestion_jobs(
    timeout_seconds: int = Query(300, ge=60, le=3600),
    user: AuthenticatedUser = Depends(require_admin),
):
    """Platform administrator endpoint to recover stale/orphaned jobs whose worker heartbeat timed out."""
    job_mgr = await get_job_manager()
    recovered_ids = await job_mgr.recover_stale_jobs(heartbeat_timeout_seconds=timeout_seconds)
    return {
        "recovered_count": len(recovered_ids),
        "recovered_job_ids": recovered_ids,
        "timeout_seconds": timeout_seconds,
    }
