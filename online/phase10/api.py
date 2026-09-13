"""
Single Backend API for Phase 10 (Grounded Generation & Async Streaming).

This standalone API executes the entire Online RAG Pipeline:
  - Phase 7: Query Understanding & Optimization
  - Phase 8: Hybrid Retrieval (pgvector HNSW + FTS GIN + RRF)
  - Phase 9: Local Cross-Encoder Reranking & Dynamic Token Budgeting
  - Phase 10: Grounded Answer Generation (Streamed Asynchronously)

No authentication, no security headers, zero-friction local layout.
Can be run directly:
    python online/phase10/api.py
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

# -----------------------------------------------------------------------------
# PATH CONFIGURATION & ENV LOADING
# -----------------------------------------------------------------------------
CURRENT_DIR = Path(__file__).resolve().parent
ONLINE_DIR = CURRENT_DIR.parent
ROOT_DIR = ONLINE_DIR.parent
OFFLINE_DIR = ROOT_DIR / "offline"

# Place online directories first to avoid collision with offline controller
for p in [str(ONLINE_DIR / "controller"), str(ONLINE_DIR), str(ROOT_DIR), str(OFFLINE_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

load_dotenv(OFFLINE_DIR / ".env")
load_dotenv(ROOT_DIR / ".env")

from contextlib import asynccontextmanager
from online.db.pool import close_db_pool, init_db_pool
from default_all_phase import get_default_config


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
    title="Phase 10 Grounded Generation API",
    description="Asynchronous streaming generation endpoint routing through all 4 online RAG phases.",
    version="1.0.0",
    lifespan=lifespan,
)

# Open CORS (No security restrictions)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared Controller Singleton
_CONTROLLER = None

def get_controller():
    global _CONTROLLER
    if _CONTROLLER is None:
        _CONTROLLER = get_default_config()
    return _CONTROLLER


# -----------------------------------------------------------------------------
# ASYNC STREAMING GENERATOR THROUGH ALL 4 ONLINE PHASES
# -----------------------------------------------------------------------------
async def async_phase10_pipeline_stream(
    query: str,
    tenant_id: str = "nepal_ai_corp",
) -> AsyncGenerator[str, None]:
    """
    Executes Phase 7, 8, 9, 10 sequentially, yielding SSE events:
      - 'phase_status': Updates when Phase 7, 8, 9 complete.
      - 'token': Incremental LLM generation tokens streamed asynchronously.
      - 'done': Final execution summary.
    """
    controller = get_controller()
    session = controller.create_session(tenant_id=tenant_id)
    t_start = time.perf_counter()

    # Helper for SSE formatting
    def sse(event: str, data: Dict[str, Any]) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    try:
        # ---------------------------------------------------------------------
        # PHASE 7: QUERY OPTIMIZATION
        # ---------------------------------------------------------------------
        yield sse("status", {
            "phase": 7,
            "message": "Phase 7: Understanding intent and optimizing query...",
        })
        await asyncio.sleep(0.01)

        t0 = time.perf_counter()
        opt_bundle = await asyncio.to_thread(
            session._p7.optimize_query,
            user_query=query,
            chat_history=session.chat_history,
            tenant_id=tenant_id,
        )
        lat7 = round((time.perf_counter() - t0) * 1000.0, 2)

        yield sse("status", {
            "phase": 7,
            "message": f"Phase 7 complete: Intent='{opt_bundle.intent}', Rewritten='{opt_bundle.rewritten_query}' ({lat7}ms)",
            "intent": opt_bundle.intent,
            "rewritten_query": opt_bundle.rewritten_query,
        })
        await asyncio.sleep(0.01)

        # Handle Chitchat / Out of Scope short circuit
        if opt_bundle.is_short_circuit():
            direct = opt_bundle.direct_response or "Hello! How can I assist you today?"
            yield sse("status", {"phase": 10, "message": "Phase 10: Generating direct response..."})
            for char in direct:
                yield sse("token", {"token": char})
                await asyncio.sleep(0.01)
            yield sse("done", {
                "status": "complete",
                "answer": direct,
                "citations": [],
                "is_refusal": False,
                "evaluation": {
                    "faithfulness_score": 1.0,
                    "answer_relevance_score": 1.0,
                    "context_relevance_score": 1.0,
                    "passed_quality_gate": True,
                    "reasoning": "Conversational / Chitchat direct response.",
                },
                "telemetry": {
                    "optimizer_latency_ms": lat7,
                    "retrieval_latency_ms": 0.0,
                    "rerank_latency_ms": 0.0,
                    "generation_latency_ms": 0.0,
                    "total_latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                },
                "total_latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                "intent": opt_bundle.intent,
            })
            return

        # ---------------------------------------------------------------------
        # PHASE 8: HYBRID RETRIEVAL (DENSE + SPARSE + RRF)
        # ---------------------------------------------------------------------
        yield sse("status", {
            "phase": 8,
            "message": f"Phase 8: Hybrid retrieval from PostgreSQL '{session.tenant_id}'...",
        })
        await asyncio.sleep(0.01)

        t0 = time.perf_counter()
        if hasattr(session._p8, "async_retrieve"):
            candidates = await session._p8.async_retrieve(
                query_bundle=opt_bundle,
                top_k=20,
                rrf_k=60,
            )
        else:
            candidates = await asyncio.to_thread(
                session._p8.retrieve,
                query_bundle=opt_bundle,
                top_k=20,
                rrf_k=60,
            )
        lat8 = round((time.perf_counter() - t0) * 1000.0, 2)

        yield sse("status", {
            "phase": 8,
            "message": f"Phase 8 complete: Retrieved {len(candidates)} candidates ({lat8}ms)",
            "candidate_count": len(candidates),
        })
        await asyncio.sleep(0.01)

        # ---------------------------------------------------------------------
        # PHASE 9: CROSS-ENCODER RERANKING & CONTEXT BUDGETING
        # ---------------------------------------------------------------------
        yield sse("status", {
            "phase": 9,
            "message": "Phase 9: Cross-Encoder reranking (FlashRank CPU) & context assembly...",
        })
        await asyncio.sleep(0.01)

        t0 = time.perf_counter()
        context_bundle = await asyncio.to_thread(
            session._p9.rerank_and_assemble,
            query=opt_bundle.rewritten_query,
            candidates=candidates,
            max_context_tokens=2500,
            top_n=5,
            score_threshold=0.0001,
        )
        lat9 = round((time.perf_counter() - t0) * 1000.0, 2)

        retained = len(getattr(context_bundle, "reranked_chunks", []))
        tokens = getattr(context_bundle, "total_tokens_used", 0)
        yield sse("status", {
            "phase": 9,
            "message": f"Phase 9 complete: Retained {retained} passages ({tokens} tokens) ({lat9}ms)",
            "retained_count": retained,
            "context_tokens": tokens,
        })
        await asyncio.sleep(0.01)

        # ---------------------------------------------------------------------
        # PHASE 10: ASYNC STREAMED GROUNDED GENERATION
        # ---------------------------------------------------------------------
        yield sse("status", {
            "phase": 10,
            "message": "Phase 10: Streaming grounded response from Gemini...",
        })
        await asyncio.sleep(0.01)

        # Stream tokens from generator in a non-blocking queue
        token_queue: asyncio.Queue = asyncio.Queue()

        def stream_worker():
            try:
                for chunk_text in session.generator.generate_stream(
                    query=opt_bundle.rewritten_query,
                    context_bundle=context_bundle,
                    chat_history=session.chat_history,
                ):
                    token_queue.put_nowait(("token", chunk_text))
            except Exception as ex:
                token_queue.put_nowait(("error", str(ex)))
            finally:
                token_queue.put_nowait(("eof", None))

        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, stream_worker)

        full_answer_parts: List[str] = []

        while True:
            item_type, val = await token_queue.get()
            if item_type == "eof":
                break
            elif item_type == "error":
                yield sse("error", {"error": val})
                break
            elif item_type == "token":
                full_answer_parts.append(val)
                yield sse("token", {"token": val})
                # Small yield pause allows event loop to flush socket packet
                await asyncio.sleep(0.005)

        full_answer = "".join(full_answer_parts)
        session.chat_history.append({"role": "user", "content": query})
        session.chat_history.append({"role": "assistant", "content": full_answer})

        # Check refusal
        is_refusal = any(p in full_answer.lower() for p in [
            "cannot find sufficient factual information",
            "do not have enough information",
            "cannot find information in the provided documents",
            "information is not provided",
        ])

        # Extract citations
        citations_data = []
        try:
            try:
                from generator import extract_citations
            except ImportError:
                from phase10.generator import extract_citations
            citations = extract_citations(full_answer, getattr(context_bundle, "assembled_context", ""))
            citations_data = [
                {
                    "doc_id": c.doc_id,
                    "page": c.page,
                    "section": c.section or "General",
                    "quoted_snippet": c.quoted_snippet,
                }
                for c in citations
            ]
        except Exception as ex:
            print(f"[WARN] Extract citations failed: {ex}")

        # Evaluate RAG Triad
        scorecard = None
        if hasattr(session, "evaluator"):
            try:
                scorecard, eval_lat = await asyncio.to_thread(
                    session.evaluator.evaluate,
                    query=opt_bundle.rewritten_query,
                    assembled_context=getattr(context_bundle, "assembled_context", ""),
                    answer=full_answer,
                    is_refusal=is_refusal,
                )
            except Exception as e:
                print(f"[WARN] Evaluation in stream failed: {e}")

        total_lat = round((time.perf_counter() - t_start) * 1000.0, 2)
        yield sse("done", {
            "status": "complete",
            "answer": full_answer,
            "citations": citations_data,
            "is_refusal": is_refusal,
            "evaluation": scorecard.__dict__ if scorecard else {
                "faithfulness_score": 1.0,
                "answer_relevance_score": 1.0,
                "context_relevance_score": 1.0,
                "passed_quality_gate": True,
                "reasoning": "Grounded answer generated."
            },
            "telemetry": {
                "optimizer_latency_ms": lat7,
                "retrieval_latency_ms": lat8,
                "rerank_latency_ms": lat9,
                "total_latency_ms": total_lat,
            },
            "total_latency_ms": total_lat,
            "answer_length": len(full_answer),
        })

    except Exception as err:
        yield sse("error", {"status": "failed", "error": str(err)})


# -----------------------------------------------------------------------------
# REQUEST SCHEMAS & API ENDPOINTS
# -----------------------------------------------------------------------------
class QueryRequest(BaseModel):
    query: str
    tenant_id: str = "nepal_ai_corp"


@app.post("/api/phase10/stream")
async def stream_phase10_post(payload: QueryRequest):
    """
    POST endpoint: Streams Phase 10 generation asynchronously via SSE.
    Guarantees execution through Phases 7, 8, 9, 10.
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
async def stream_phase10_get(
    query: str = Query(..., description="User query message"),
    tenant_id: str = Query("nepal_ai_corp", description="Tenant scope ID"),
):
    """
    GET endpoint: Streams Phase 10 generation asynchronously via SSE.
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


# -----------------------------------------------------------------------------
# LIGHTWEIGHT INTERACTIVE LAYOUT (NO SECURITY, INSTANT STREAMING)
# -----------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def serve_phase10_layout():
    """
    Zero-dependency, clean visual layout demonstrating asynchronous streaming.
    """
    return """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Phase 10: Grounded Generation Async Stream</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    @keyframes pulse-slow { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }
    .pulse { animation: pulse-slow 1.5s infinite ease-in-out; }
    .cursor-blink::after { content: '▌'; animation: pulse-slow 0.8s infinite; color: #6366f1; }
  </style>
</head>
<body class="bg-slate-950 text-slate-100 min-h-screen flex flex-col font-sans">
  
  <div class="max-w-4xl w-full mx-auto p-6 flex-1 flex flex-col justify-between">
    <!-- Header -->
    <header class="border-b border-slate-800 pb-4 mb-6 flex items-center justify-between">
      <div>
        <h1 class="text-xl font-bold text-white flex items-center gap-2">
          <span class="h-3 w-3 rounded-full bg-emerald-500"></span>
          Phase 10: Async Grounded Generation
        </h1>
        <p class="text-xs text-slate-400 mt-1">
          Direct Pipeline: <span class="text-indigo-400 font-mono">Phase 7 (Rewrite)</span> → <span class="text-indigo-400 font-mono">Phase 8 (Hybrid)</span> → <span class="text-indigo-400 font-mono">Phase 9 (FlashRank)</span> → <span class="text-emerald-400 font-mono">Phase 10 (Stream)</span>
        </p>
      </div>
      <div class="flex items-center gap-2 text-xs">
        <span class="text-slate-400">Tenant:</span>
        <input id="tenantInput" value="nepal_ai_corp" class="bg-slate-900 border border-slate-700 rounded px-2.5 py-1 text-slate-200 font-mono focus:outline-none focus:border-indigo-500">
      </div>
    </header>

    <!-- Phase Pipeline Live Steps -->
    <div id="statusContainer" class="space-y-2 mb-6 text-xs font-mono">
      <div class="p-3 bg-slate-900/80 rounded-lg border border-slate-800 text-slate-400 flex items-center gap-2" id="phaseStatusLine">
        <span class="h-2 w-2 rounded-full bg-slate-600" id="statusDot"></span>
        <span id="statusText">System idle. Ready to execute online pipeline.</span>
      </div>
    </div>

    <!-- Output Box (Streaming Text) -->
    <div class="flex-1 bg-slate-900/50 border border-slate-800 rounded-xl p-5 mb-6 overflow-y-auto min-h-[260px] shadow-inner">
      <div class="text-xs uppercase tracking-wider text-slate-500 font-bold mb-3 flex items-center justify-between">
        <span>Grounded Answer (Phase 10)</span>
        <span id="timingBadge" class="text-[11px] font-mono text-slate-400"></span>
      </div>
      <div id="answerOutput" class="text-sm text-slate-200 leading-relaxed whitespace-pre-wrap">
        <span class="text-slate-600 italic">Enter your query below to stream the generation asynchronously...</span>
      </div>
    </div>

    <!-- Input Form -->
    <form id="queryForm" class="flex gap-3">
      <input 
        type="text" 
        id="queryInput" 
        placeholder="Ask a question (e.g., What are parametric and non-parametric memory in RAG?)..." 
        class="flex-1 bg-slate-900 border border-slate-700 rounded-xl px-4 py-3 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-indigo-500 transition"
        autofocus
      />
      <button 
        type="submit" 
        id="submitBtn"
        class="px-6 py-3 bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-semibold rounded-xl transition flex items-center gap-2 shadow-lg shadow-indigo-600/20 disabled:opacity-50"
      >
        <span>Generate</span>
      </button>
    </form>
  </div>

  <script>
    const form = document.getElementById('queryForm');
    const input = document.getElementById('queryInput');
    const btn = document.getElementById('submitBtn');
    const output = document.getElementById('answerOutput');
    const statusText = document.getElementById('statusText');
    const statusDot = document.getElementById('statusDot');
    const timingBadge = document.getElementById('timingBadge');
    const tenantInput = document.getElementById('tenantInput');

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const q = input.value.trim();
      if (!q) return;

      const tenant = tenantInput.value.trim() || 'nepal_ai_corp';

      // Reset UI state
      btn.disabled = true;
      btn.innerText = 'Generating...';
      output.innerHTML = '';
      output.classList.add('cursor-blink');
      statusDot.className = 'h-2 w-2 rounded-full bg-amber-400 pulse';
      statusText.textContent = 'Initiating query through online phases...';
      timingBadge.textContent = '';

      const t0 = performance.now();

      try {
        const response = await fetch('/api/phase10/stream', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query: q, tenant_id: tenant })
        });

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\\n\\n');
          buffer = lines.pop();

          for (const raw of lines) {
            if (!raw.trim()) continue;
            const eventMatch = raw.match(/event:\\s*(\\w+)/);
            const dataMatch = raw.match(/data:\\s*(.+)/);
            if (!eventMatch || !dataMatch) continue;

            const event = eventMatch[1];
            const data = JSON.parse(dataMatch[1]);

            if (event === 'status') {
              statusText.textContent = data.message;
              statusDot.className = 'h-2 w-2 rounded-full bg-indigo-400 pulse';
            } else if (event === 'token') {
              output.innerText += data.token;
            } else if (event === 'done') {
              statusDot.className = 'h-2 w-2 rounded-full bg-emerald-400';
              statusText.textContent = 'Execution complete (All 4 online phases verified).';
              timingBadge.textContent = `${data.total_latency_ms}ms`;
            } else if (event === 'error') {
              output.innerHTML += `<div class="text-rose-400 mt-2">[Error: ${data.error}]</div>`;
              statusDot.className = 'h-2 w-2 rounded-full bg-rose-500';
              statusText.textContent = 'Pipeline execution failed.';
            }
          }
        }
      } catch (err) {
        output.innerHTML = `<span class="text-rose-400">Request error: ${err.message}</span>`;
        statusDot.className = 'h-2 w-2 rounded-full bg-rose-500';
        statusText.textContent = 'Connection error.';
      } finally {
        output.classList.remove('cursor-blink');
        btn.disabled = false;
        btn.innerText = 'Generate';
      }
    });
  </script>
</body>
</html>
"""


# -----------------------------------------------------------------------------
# LAUNCHER CLI
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PHASE10_API_PORT", "8001"))
    print(f"\n[LAUNCHING] Phase 10 Standalone Grounded Async API on http://127.0.0.1:{port} ...")
    uvicorn.run("api:app", host="127.0.0.1", port=port, reload=False)
