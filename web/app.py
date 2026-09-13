"""
Enterprise Multi-Tenant RAG Web Application with Real-Time Phase Visualizer.

Serves an interactive dashboard allowing users to:
1. Manage Multi-Tenancy (scoped database views & uploads).
2. Upload PDFs and observe the Offline Pipeline (Phases 1-6) executing in REAL TIME via Server-Sent Events (SSE).
3. Chat with the Online Pipeline (Phases 7-10) with real-time inspection of Intent, Hybrid Search, Reranking, Citations, and RAG Triad.
"""

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, Generator, List, Optional

from contextlib import asynccontextmanager
import dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import psycopg2
from psycopg2.extras import RealDictCursor

# -----------------------------------------------------------------------------
# DIRECTORY & ENVIRONMENT SETUP
# -----------------------------------------------------------------------------
WEB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_DIR.parent
OFFLINE_DIR = PROJECT_ROOT / "offline"
ONLINE_DIR = PROJECT_ROOT / "online"
STORES_DIR = OFFLINE_DIR / "stores"

# Add online to sys.path
if str(ONLINE_DIR) not in sys.path:
    sys.path.insert(0, str(ONLINE_DIR))

# Load environment
dotenv.load_dotenv(OFFLINE_DIR / ".env")
dotenv.load_dotenv(PROJECT_ROOT / ".env")

from online.db.pool import acquire_connection, close_db_pool, get_db_pool, init_db_pool


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager opening and closing the asyncpg connection pool."""
    try:
        await init_db_pool()
    except Exception as e:
        print(f"[WARN] Failed to initialize asyncpg pool: {e}")
    yield
    try:
        await close_db_pool()
    except Exception as e:
        print(f"[WARN] Failed to close asyncpg pool: {e}")


app = FastAPI(
    title="Enterprise Multi-Tenant RAG Platform",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db_connection():
    """Fallback synchronous connection for legacy offline routines."""
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", 5432)),
        user=os.getenv("POSTGRES_USER", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD", "zenith123"),
        dbname=os.getenv("POSTGRES_DB", "Ragstore"),
    )


# -----------------------------------------------------------------------------
# DYNAMIC OFFLINE PACKAGE LOADER
# -----------------------------------------------------------------------------
def register_offline_pkg(name: str, rel_path: str):
    dir_path = (OFFLINE_DIR / rel_path).resolve()
    init_path = dir_path / "__init__.py"
    if not init_path.exists():
        raise FileNotFoundError(f"Missing __init__.py in: {dir_path}")

    parent_str = str(dir_path.parent)
    if parent_str not in sys.path:
        sys.path.insert(0, parent_str)

    spec = importlib.util.spec_from_file_location(
        name,
        str(init_path),
        submodule_search_locations=[str(dir_path)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_offline_modules():
    p1 = register_offline_pkg("ingestion", "phase1(ingestion)/ingestion")
    p2 = register_offline_pkg("phase2", "phase2(chunking)")
    p4 = register_offline_pkg("phase4", "phase4(semantic+normalization)")
    p3 = register_offline_pkg("phase3", "phase3(metadataadd)")
    p5 = register_offline_pkg("phase5", "phase5(embedding)")
    p6 = register_offline_pkg("phase6", "phase6(storage)")
    return p1, p2, p4, p3, p5, p6


# -----------------------------------------------------------------------------
# ONLINE PIPELINE LOADER
# -----------------------------------------------------------------------------
if str(ONLINE_DIR) not in sys.path:
    sys.path.insert(0, str(ONLINE_DIR))

from controller.default_all_phase import get_default_config


# -----------------------------------------------------------------------------
# API ROUTES
# -----------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    """Serves the single-page application dashboard."""
    template_path = WEB_DIR / "templates" / "index.html"
    if not template_path.exists():
        raise HTTPException(status_code=404, detail="Template not found")
    return template_path.read_text(encoding="utf-8")


@app.get("/api/health")
async def health_check():
    """Health status and database connectivity using async connection pool."""
    db_ok = False
    doc_count = 0
    try:
        async with acquire_connection() as conn:
            doc_count = await conn.fetchval("SELECT count(*) FROM document_chunks;")
        db_ok = True
    except Exception as e:
        db_ok = False

    return {
        "status": "healthy",
        "database_connected": db_ok,
        "total_chunks_stored": doc_count,
        "pool_engine": "asyncpg",
        "gemini_api_configured": bool(os.getenv("GEMINI_API_KEY")),
    }


@app.get("/api/tenants")
async def get_tenants():
    """Returns all active tenant IDs in the database using async connection pool."""
    try:
        async with acquire_connection() as conn:
            records = await conn.fetch("SELECT DISTINCT tenant_id FROM document_chunks ORDER BY tenant_id;")
            rows = [r["tenant_id"] for r in records]
        if "nepal_ai_corp" not in rows:
            rows.insert(0, "nepal_ai_corp")
        return {"tenants": rows}
    except Exception as e:
        return {"tenants": ["nepal_ai_corp"]}


@app.get("/api/tenants/{tenant_id}/documents")
async def get_tenant_documents(tenant_id: str):
    """Returns stored documents and metadata for a specific tenant using async connection pool."""
    try:
        async with acquire_connection() as conn:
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
                tenant_id,
            )
        documents = []
        for r in records:
            d = dict(r)
            if d.get("created_at"):
                d["created_at"] = d["created_at"].strftime("%Y-%m-%d %H:%M:%S")
            documents.append(d)
        return {"tenant_id": tenant_id, "documents": documents}
    except Exception as e:
        return {"tenant_id": tenant_id, "documents": [], "error": str(e)}


@app.delete("/api/tenants/{tenant_id}/documents/{doc_id}")
async def delete_single_document(tenant_id: str, doc_id: str):
    """
    Deletes a single document and its chunks for the specified tenant from both PostgreSQL
    and local store directories (pdf, md, chunks, normalized, enriched, embed).
    """
    try:
        deleted_count = 0
        async with acquire_connection() as conn:
            res = await conn.execute(
                "DELETE FROM document_chunks WHERE tenant_id = $1 AND doc_id = $2;",
                tenant_id,
                doc_id,
            )
            parts = res.split()
            if len(parts) == 2 and parts[1].isdigit():
                deleted_count = int(parts[1])

            has_docs = await conn.fetchval(
                "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name = 'documents');"
            )
            if has_docs:
                await conn.execute("DELETE FROM documents WHERE tenant_id = $1 AND doc_id = $2;", tenant_id, doc_id)

        # Remove local store files for this doc_id
        removed_files = []
        for sub, ext in [
            ("pdf_store", ".pdf"),
            ("md_store", ".md"),
            ("chunks_store", ".json"),
            ("normalized_chunks_store", ".json"),
            ("enriched_chunks_store", ".json"),
            ("embed_store", ".json"),
        ]:
            file_path = STORES_DIR / sub / f"{doc_id}{ext}"
            if file_path.exists():
                file_path.unlink()
                removed_files.append(f"{sub}/{file_path.name}")

        return {
            "status": "success",
            "message": f"Document '{doc_id}' deleted successfully.",
            "tenant_id": tenant_id,
            "doc_id": doc_id,
            "deleted_chunks": deleted_count,
            "removed_files": removed_files,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {e}")


@app.post("/api/database/purge")
async def purge_all_data():
    """Purges all stores and truncates the document_chunks table using asyncpg."""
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

        # Truncate DB via async connection pool
        async with acquire_connection() as conn:
            await conn.execute("TRUNCATE TABLE document_chunks RESTART IDENTITY CASCADE;")
            has_docs = await conn.fetchval(
                "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name = 'documents');"
            )
            if has_docs:
                await conn.execute("TRUNCATE TABLE documents RESTART IDENTITY CASCADE;")

        return {"status": "success", "message": "All stores and database records wiped cleanly."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# -----------------------------------------------------------------------------
# REAL-TIME STREAMING INGESTION (SSE)
# -----------------------------------------------------------------------------
@app.post("/api/ingest/stream")
async def stream_ingest_pipeline(
    file: UploadFile = File(...),
    tenant_id: str = Form("nepal_ai_corp"),
    fast_ingest: bool = Form(True),
    skip_normalization: bool = Form(True),
    overwrite: bool = Form(False),
):
    """
    Executes the Offline Pipeline with real-time Server-Sent Events (SSE).
    Streams live status, heartbeats, previews, and metrics for Phases 1, 2, 2.5, 3, 5, and 6.
    """
    filename = file.filename
    if not filename or not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF documents are supported for upload.")

    pdf_path = STORES_DIR / "pdf_store" / filename
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    # Save uploaded file
    with open(pdf_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    doc_stem = pdf_path.stem

    async def event_stream() -> Generator[str, None, None]:
        def sse(event: str, data: Dict[str, Any]) -> str:
            return f"event: {event}\ndata: {json.dumps(data)}\n\n"

        async def run_with_heartbeat(task: asyncio.Task, phase_num: float, phase_title: str):
            stage_t0 = time.perf_counter()
            while True:
                done, _ = await asyncio.wait({task}, timeout=1.5)
                if task in done:
                    break
                elapsed = time.perf_counter() - stage_t0
                yield sse("phase_progress", {
                    "phase": phase_num,
                    "title": phase_title,
                    "elapsed": round(elapsed, 1),
                    "message": f"{phase_title} running ({round(elapsed, 1)}s elapsed)...",
                })

        total_t0 = time.perf_counter()
        current_phase: float = 1

        yield sse("init", {
            "filename": filename,
            "doc_id": doc_stem,
            "tenant_id": tenant_id,
            "fast_ingest": fast_ingest,
            "skip_normalization": skip_normalization,
            "overwrite": overwrite,
        })
        await asyncio.sleep(0.05)

        try:
            p1, p2, p4, p3, p5, p6 = load_offline_modules()

            # =================================================================
            # PHASE 1: INGESTION
            # =================================================================
            current_phase = 1
            yield sse("phase_start", {
                "phase": 1,
                "title": "Phase 1: Ingestion & Document Parsing",
                "message": f"Parsing layout and text (Fast Mode: {fast_ingest})...",
            })
            await asyncio.sleep(0.05)

            md_path = STORES_DIR / "md_store" / f"{doc_stem}.md"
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
                task1 = asyncio.create_task(
                    asyncio.to_thread(
                        p1.ingestion, str(pdf_path), config=cfg1, image_output_dir=STORES_DIR / "md_store" / "images"
                    )
                )
                async for p_msg in run_with_heartbeat(task1, 1, "Phase 1: Ingestion"):
                    yield p_msg
                md_text = await task1
                lat1 = time.perf_counter() - t0
                is_cached = False
                md_path.parent.mkdir(parents=True, exist_ok=True)
                md_path.write_text(md_text, encoding="utf-8")

            yield sse("phase_done", {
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
            yield sse("phase_start", {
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

            chunks_json = STORES_DIR / "chunks_store" / f"{doc_stem}.json"
            chunks_json.parent.mkdir(parents=True, exist_ok=True)
            with open(chunks_json, "w", encoding="utf-8") as f:
                json.dump(chunks, f, indent=2, ensure_ascii=False)

            yield sse("phase_done", {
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
            if skip_normalization:
                norm_chunks = chunks
                yield sse("phase_done", {
                    "phase": 2.5,
                    "title": "Phase 2.5: Semantic Normalization",
                    "status": "skipped",
                    "message": "Skipped via --skip-normalization (Directly using raw chunks to conserve quota & latency).",
                })
            else:
                yield sse("phase_start", {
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

                norm_json = STORES_DIR / "normalized_chunks_store" / f"{doc_stem}.json"
                norm_json.parent.mkdir(parents=True, exist_ok=True)
                with open(norm_json, "w", encoding="utf-8") as f:
                    json.dump(norm_chunks, f, indent=2, ensure_ascii=False)

                yield sse("phase_done", {
                    "phase": 2.5,
                    "title": "Phase 2.5: Semantic Normalization",
                    "elapsed": round(lat4, 2),
                    "chunks_count": len(norm_chunks),
                })
            await asyncio.sleep(0.05)

            # =================================================================
            # PHASE 3: METADATA ENRICHMENT
            # =================================================================
            current_phase = 3
            yield sse("phase_start", {
                "phase": 3,
                "title": "Phase 3: Metadata Enrichment",
                "message": "Attaching token counts, page spans, table metadata & neighbor pointers...",
            })
            await asyncio.sleep(0.05)

            t0 = time.perf_counter()
            doc_meta = {
                "doc_id": doc_stem,
                "source": filename,
                "tenant_id": tenant_id,
            }
            task3 = asyncio.create_task(asyncio.to_thread(p3.add_metadata, norm_chunks, doc_metadata=doc_meta))
            async for p_msg in run_with_heartbeat(task3, 3, "Phase 3: Metadata Enrichment"):
                yield p_msg
            enriched = await task3
            lat3 = time.perf_counter() - t0

            enriched_json = STORES_DIR / "enriched_chunks_store" / f"{doc_stem}.json"
            enriched_json.parent.mkdir(parents=True, exist_ok=True)
            with open(enriched_json, "w", encoding="utf-8") as f:
                json.dump(enriched, f, indent=2, ensure_ascii=False)

            total_tokens = sum(item["metadata"].get("token_count", 0) for item in enriched)
            yield sse("phase_done", {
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
            yield sse("phase_start", {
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

            embed_json = STORES_DIR / "embed_store" / f"{doc_stem}.json"
            embed_json.parent.mkdir(parents=True, exist_ok=True)
            with open(embed_json, "w", encoding="utf-8") as f:
                json.dump(embedded, f, indent=2, ensure_ascii=False)

            yield sse("phase_done", {
                "phase": 5,
                "title": "Phase 5: Vector Embedding",
                "elapsed": round(lat5, 2),
                "count": len(embedded),
                "dimension": 768,
                "model": cfg5.model_name,
            })
            await asyncio.sleep(0.05)

            # =================================================================
            # PHASE 6: POSTGRESQL VECTOR STORAGE
            # =================================================================
            current_phase = 6
            yield sse("phase_start", {
                "phase": 6,
                "title": "Phase 6: PostgreSQL Storage & Indexing",
                "message": f"Upserting {len(embedded)} vectors into table 'document_chunks' with HNSW & FTS GIN...",
            })
            await asyncio.sleep(0.05)

            store_cls = getattr(p6, "PgVectorStore", None) or getattr(getattr(p6, "store", None), "PgVectorStore", None)
            init_db_fn = getattr(p6, "init_db", None) or getattr(getattr(p6, "database", None), "init_db", None)
            db_cfg_cls = getattr(p6, "DatabaseConfig", None) or getattr(getattr(p6, "config", None), "DatabaseConfig", None)
            db_cfg = db_cfg_cls.from_env()

            try:
                schema_path = OFFLINE_DIR / "phase6(storage)" / "schema.sql"
                await asyncio.to_thread(init_db_fn, config=db_cfg, schema_file=schema_path)
            except Exception:
                pass

            store = store_cls(config=db_cfg)
            t0 = time.perf_counter()
            task6 = asyncio.create_task(
                asyncio.to_thread(
                    store.ingest_chunks,
                    chunks=embedded,
                    tenant_id=tenant_id,
                    doc_id=doc_stem,
                )
            )
            async for p_msg in run_with_heartbeat(task6, 6, "Phase 6: Vector Storage"):
                yield p_msg
            inserted_count = await task6
            lat6 = time.perf_counter() - t0

            yield sse("phase_done", {
                "phase": 6,
                "title": "Phase 6: PostgreSQL Storage & Indexing",
                "elapsed": round(lat6, 2),
                "inserted_count": inserted_count,
                "tenant_id": tenant_id,
                "table": "document_chunks",
                "indexes": ["HNSW (Cosine)", "GIN (metadata)", "GIN (Full-Text Search)"],
            })
            await asyncio.sleep(0.05)

            # =================================================================
            # PIPELINE COMPLETED
            # =================================================================
            total_elapsed = time.perf_counter() - total_t0
            yield sse("complete", {
                "status": "success",
                "filename": filename,
                "doc_id": doc_stem,
                "tenant_id": tenant_id,
                "total_chunks": inserted_count,
                "total_elapsed": round(total_elapsed, 2),
            })

        except Exception as err:
            import traceback
            traceback.print_exc()
            yield sse("error", {
                "status": "failed",
                "phase": current_phase,
                "error": str(err),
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
# INTERACTIVE ONLINE RAG QUERY WITH LIVE PHASE VISUALIZER
# -----------------------------------------------------------------------------
class QueryRequest(BaseModel):
    query: str
    tenant_id: str = "nepal_ai_corp"


@app.post("/api/query")
async def execute_rag_query(payload: QueryRequest):
    """
    Executes question answering through Phases 7, 8, 9, 10 strictly scoped to tenant_id.
    Returns complete breakdown of Intent, Rewritten query, Hybrid Retrieval,
    FlashRank Reranking, Grounded Answer, Citations, and RAG Triad Scorecard.
    """
    cleaned_query = payload.query.strip()
    if not cleaned_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    controller = get_default_config()
    session = controller.create_session(tenant_id=payload.tenant_id)

    # Execute full query
    resp = await asyncio.to_thread(
        session.chat,
        message=cleaned_query,
        tenant_id=payload.tenant_id,
    )

    # Return structured details for frontend visualizer
    citations_data = [
        {
            "doc_id": c.doc_id,
            "page": c.page,
            "section": c.section or "General",
            "quoted_snippet": c.quoted_snippet,
        }
        for c in resp.citations
    ]

    return {
        "answer": resp.answer,
        "is_refusal": resp.is_refusal,
        "citations": citations_data,
        "telemetry": resp.telemetry.__dict__,
        "evaluation": resp.evaluation.__dict__,
        "tenant_id": payload.tenant_id,
    }


# -----------------------------------------------------------------------------
# PHASE 10 ASYNC STREAMING GENERATION ROUTE
# -----------------------------------------------------------------------------
from phase10.api import async_phase10_pipeline_stream

@app.post("/api/phase10/stream")
async def api_phase10_stream_post(payload: QueryRequest):
    """
    Direct asynchronous streaming endpoint for Phase 10 Grounded Generation.
    Guarantees query executes through Phase 7, 8, 9, and streams Phase 10 tokens.
    """
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    return StreamingResponse(
        async_phase10_pipeline_stream(query=payload.query.strip(), tenant_id=payload.tenant_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/phase10/stream")
async def api_phase10_stream_get(
    query: str = Query(..., description="User question"),
    tenant_id: str = Query("nepal_ai_corp", description="Tenant ID"),
):
    """
    Direct GET streaming endpoint for Phase 10 Grounded Generation.
    """
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    return StreamingResponse(
        async_phase10_pipeline_stream(query=query.strip(), tenant_id=tenant_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn
    print("\n[STARTING] Enterprise Multi-Tenant RAG Web Dashboard on http://127.0.0.1:8000 ...")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
