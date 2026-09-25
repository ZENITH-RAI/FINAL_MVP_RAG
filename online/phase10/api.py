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
import logging
import os
import queue
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field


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
from online.db.pool import close_db_pool, get_db_pool, init_db_pool
from default_all_phase import get_default_config
from web.rate_limiter import get_rate_limiter

try:
    from online.auth import (
        AuthenticatedUser,
        Permission,
        Role,
        create_stream_token,
        enforce_tenant_scope,
        get_current_user,
        require_admin,
        require_corpus_manager,
        require_permission,
        require_role,
        require_tenant_admin,
        require_uploader,
    )
except ImportError:
    from auth import (
        AuthenticatedUser,
        Permission,
        Role,
        create_stream_token,
        enforce_tenant_scope,
        get_current_user,
        require_admin,
        require_corpus_manager,
        require_permission,
        require_role,
        require_tenant_admin,
        require_uploader,
    )

from online.security.audit import SecurityEventType, get_audit_logger
from online.security.secrets import scrub_secrets, validate_secrets_on_startup

try:
    from online.sessions.store import (
        BaseSessionStore,
        ConcurrentSessionConflictError,
        SessionExpiredError,
        SessionNotFoundError,
        SessionOwnershipError,
        get_session_store,
    )
    from online.sessions.schemas import SessionData
except ImportError:
    try:
        from sessions.store import (
            BaseSessionStore,
            ConcurrentSessionConflictError,
            SessionExpiredError,
            SessionNotFoundError,
            SessionOwnershipError,
            get_session_store,
        )
        from sessions.schemas import SessionData
    except ImportError:
        get_session_store = lambda: None
        SessionData = None
        ConcurrentSessionConflictError = Exception
        SessionExpiredError = Exception
        SessionOwnershipError = Exception

try:
    from online.feedback.schemas import (
        FeedbackRecord,
        FeedbackSubmissionRequest,
        IssueType,
        ReviewRecord,
        ReviewSeverity,
        ReviewStatus,
        ReviewSubmissionRequest,
        sanitize_text,
    )
    from online.feedback.store import (
        BaseFeedbackStore,
        InMemoryFeedbackStore,
        get_feedback_store,
    )
except ImportError:
    try:
        from feedback.schemas import (
            FeedbackRecord,
            FeedbackSubmissionRequest,
            IssueType,
            ReviewRecord,
            ReviewSeverity,
            ReviewStatus,
            ReviewSubmissionRequest,
            sanitize_text,
        )
        from feedback.store import (
            BaseFeedbackStore,
            InMemoryFeedbackStore,
            get_feedback_store,
        )
    except ImportError:
        get_feedback_store = lambda: None
        FeedbackRecord = None
        FeedbackSubmissionRequest = None
        ReviewRecord = None
        ReviewSubmissionRequest = None
        IssueType = None
        ReviewStatus = None
        ReviewSeverity = None
        sanitize_text = lambda x, **kw: str(x) if x else ""

try:
    from evaluation.schemas import EvaluationReport
    from evaluation.drift_detector import (
        DriftMetricShift,
        DriftSliceReport,
        QualityDriftDetector,
        QualityDriftReport,
    )
    from evaluation.promotion_gate import (
        PromotionBlockReason,
        PromotionDecision,
        PromotionEvaluationResult,
        PromotionGate,
    )
except ImportError:
    EvaluationReport = None
    DriftMetricShift = None
    DriftSliceReport = None
    QualityDriftDetector = None
    QualityDriftReport = None
    PromotionBlockReason = None
    PromotionDecision = None
    PromotionEvaluationResult = None
    PromotionGate = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager validating secrets and managing asyncpg connection pool."""
    env = os.getenv("ENVIRONMENT", "").lower()
    strict = os.getenv("STRICT_CONFIG", "false").lower() == "true"
    if env in ("prod", "production") or strict:
        validate_secrets_on_startup(strict=strict)
    try:
        await init_db_pool()
    except Exception as e:
        print(f"[WARN] Failed to initialize asyncpg pool: {e}")
    
    # Pre-warm cross-encoder reranker
    try:
        logger.info("[STARTUP] Pre-warming FlashRank Cross-Encoder model...")
        from online.phase9.context_assembler import ContextAssembler
        # Dummy initialization to load ONNX model into memory
        ContextAssembler()
        logger.info("[STARTUP] Reranker pre-warmed successfully.")
    except Exception as e:
        logger.warning(f"[STARTUP] Failed to pre-warm reranker: {e}")
        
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

from online.security.cors import configure_cors
configure_cors(app)

from online.security.headers import configure_security_headers
configure_security_headers(app)

try:
    from online.superadmin_router import superadmin_router
    app.include_router(superadmin_router)
except Exception:
    pass

_API_START_TIME = time.time()

try:
    from core.observability import ObservabilityMiddleware, observability_router
    app.add_middleware(ObservabilityMiddleware)
    app.include_router(observability_router)
except ImportError:
    from fastapi.responses import PlainTextResponse

    @app.get("/metrics", tags=["Operations"])
    async def metrics_fallback() -> PlainTextResponse:
        """Prometheus fallback metrics endpoint for container health probes."""
        uptime = int(time.time() - _API_START_TIME)
        content = (
            f"# HELP rag_uptime_seconds Total seconds the service has been running\n"
            f"# TYPE rag_uptime_seconds counter\n"
            f"rag_uptime_seconds {uptime}\n"
            f"# HELP rag_service_info Information about the service\n"
            f"# TYPE rag_service_info gauge\n"
            f'rag_service_info{{version="1.0.0",service="rag-phase10-api"}} 1\n'
        )
        return PlainTextResponse(content, media_type="text/plain; version=0.0.4; charset=utf-8")

logger = logging.getLogger("online.phase10.api")


@app.exception_handler(HTTPException)
async def generic_http_exception_handler(request: Request, exc: HTTPException):
    """Sanitizes client HTTP error responses to prevent information leakage."""
    status_code = exc.status_code
    detail = exc.detail
    if status_code >= 500:
        logger.error("[PHASE10 ERROR] %s %s - %s", request.method, request.url.path, detail)
        return JSONResponse(
            status_code=status_code,
            content={"detail": "An internal server error occurred. Please contact the administrator."},
            headers=getattr(exc, "headers", None),
        )
    return JSONResponse(
        status_code=status_code,
        content={"detail": detail},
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


@app.post("/api/auth/stream-token", tags=["Authentication"])
async def issue_stream_token(
    user: AuthenticatedUser = Depends(get_current_user),
):
    """
    Issues a short-lived (60s), narrowly scoped stream token for browser Server-Sent Events (SSE).
    """
    token = create_stream_token(user, expires_in_seconds=60)
    return {
        "status": "success",
        "stream_token": token,
        "token_type": "Bearer",
        "expires_in": 60,
        "tenant_id": user.tenant_id,
    }

try:
    from online.phase10.config import GenerationConfig, RequestBudgetConfig
except ImportError:
    try:
        from config import GenerationConfig, RequestBudgetConfig
    except ImportError:
        GenerationConfig = None
        RequestBudgetConfig = None

if RequestBudgetConfig is None:
    from dataclasses import dataclass
    @dataclass
    class RequestBudgetConfig:
        max_query_length: int = 2000
        max_context_tokens: int = 4000
        max_output_tokens: int = 1024
        total_request_timeout_s: float = 30.0
        optimizer_timeout_s: float = 3.0
        retrieval_timeout_s: float = 5.0
        graph_timeout_s: float = 3.0
        rerank_timeout_s: float = 4.0
        generation_timeout_s: float = 20.0
        eval_timeout_s: float = 5.0
        max_stream_duration_s: float = 60.0
        stream_queue_maxsize: int = 30
        max_concurrent_requests: int = 20
        max_queued_requests: int = 50
        per_tenant_max_concurrent: int = 3
        per_tenant_rate_limit_rps: float = 5.0
        per_tenant_burst_capacity: int = 10
        max_retries: int = 3
        initial_retry_delay_s: float = 0.5
        max_retry_delay_s: float = 2.0


class TenantRateLimiter:
    """
    Per-tenant token-bucket rate limiter with active concurrency tracking.
    Prevents single aggressive tenant ("noisy neighbor") from starving capacity.
    """
    def __init__(
        self,
        max_concurrent: int = 3,
        rate_limit_rps: float = 5.0,
        burst_capacity: int = 10,
    ) -> None:
        self.max_concurrent = max_concurrent
        self.rate_limit_rps = rate_limit_rps
        self.burst_capacity = burst_capacity
        self._lock = threading.Lock()
        self._tenant_buckets: Dict[str, Dict[str, Any]] = {}

    def acquire(self, tenant_id: str) -> Tuple[bool, Optional[str], Optional[float]]:
        """
        Attempts to admit request for tenant.
        Returns: (allowed, reason_if_denied, retry_after_s)
        """
        now = time.time()
        with self._lock:
            if tenant_id not in self._tenant_buckets:
                self._tenant_buckets[tenant_id] = {
                    "tokens": float(self.burst_capacity),
                    "last_updated": now,
                    "active": 0,
                    "total_admitted": 0,
                    "total_rejected": 0,
                }

            b = self._tenant_buckets[tenant_id]

            # 1. Check concurrent in-flight requests limit
            if b["active"] >= self.max_concurrent:
                b["total_rejected"] += 1
                return False, "concurrency_limit_exceeded", 1.0

            # 2. Refill token bucket based on elapsed time
            elapsed = now - b["last_updated"]
            b["tokens"] = min(float(self.burst_capacity), b["tokens"] + elapsed * self.rate_limit_rps)
            b["last_updated"] = now

            # 3. Check token availability
            if b["tokens"] < 1.0:
                b["total_rejected"] += 1
                retry_after = round(max(0.1, (1.0 - b["tokens"]) / self.rate_limit_rps), 2)
                return False, "rate_limit_exceeded", retry_after

            # Admitted
            b["tokens"] -= 1.0
            b["active"] += 1
            b["total_admitted"] += 1
            return True, None, None

    def release(self, tenant_id: str) -> None:
        """Releases an active in-flight request slot for tenant."""
        with self._lock:
            if tenant_id in self._tenant_buckets:
                self._tenant_buckets[tenant_id]["active"] = max(
                    0, self._tenant_buckets[tenant_id]["active"] - 1
                )

    def get_stats(self) -> Dict[str, Any]:
        """Returns safe summary metrics per tenant (no sensitive data)."""
        with self._lock:
            stats = {}
            for t_id, b in self._tenant_buckets.items():
                stats[t_id] = {
                    "active_concurrent": b["active"],
                    "available_tokens": round(b["tokens"], 2),
                    "total_admitted": b["total_admitted"],
                    "total_rejected": b["total_rejected"],
                }
            return stats


_DEFAULT_BUDGET = RequestBudgetConfig()
_REQUEST_SEMAPHORE = asyncio.Semaphore(_DEFAULT_BUDGET.max_concurrent_requests)
_TENANT_LIMITER = TenantRateLimiter(
    max_concurrent=getattr(_DEFAULT_BUDGET, "per_tenant_max_concurrent", 3),
    rate_limit_rps=getattr(_DEFAULT_BUDGET, "per_tenant_rate_limit_rps", 5.0),
    burst_capacity=getattr(_DEFAULT_BUDGET, "per_tenant_burst_capacity", 10),
)
_ACTIVE_REQUESTS: int = 0
_WAITING_REQUESTS: int = 0


# -----------------------------------------------------------------------------
# OPERATIONAL READINESS & HEALTH PROBES
# -----------------------------------------------------------------------------
@app.get("/health/live", tags=["Operations"])
@app.get("/livez", tags=["Operations"])
async def liveness_probe() -> JSONResponse:
    """
    Process liveness probe (Kubernetes/Docker/orchestrator).
    Returns 200 OK if the application process and event loop are responsive.
    Does NOT depend on downstream databases or external services.
    """
    return JSONResponse(
        status_code=200,
        content={
            "status": "alive",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "active_requests": _ACTIVE_REQUESTS,
            "waiting_requests": _WAITING_REQUESTS,
            "version": "1.0.0",
        },
    )


@app.get("/health/ready", tags=["Operations"])
@app.get("/readyz", tags=["Operations"])
async def readiness_probe() -> JSONResponse:
    """
    Truthful dependency readiness probe.
    Verifies database pool connectivity and schema status.
    Returns HTTP 200 if ready to serve traffic, or HTTP 503 if critical dependencies are down.
    """
    dependencies: Dict[str, Any] = {}
    is_ready = True

    # 1. Check PostgreSQL Database Pool
    db_status = "unreachable"
    try:
        import online.db.pool as db_pool_mod
        pool = await db_pool_mod.get_db_pool()
        async with pool.acquire() as conn:
            val = await conn.fetchval("SELECT 1;")
            if val == 1:
                dependencies["database"] = {"status": "connected"}
                db_status = "connected"
            else:
                dependencies["database"] = {"status": "unhealthy", "error": f"Unexpected ping value {val}"}
                db_status = "unhealthy"
                is_ready = False
    except Exception as db_err:
        logger.error("[READINESS] Database connection probe failed: %s", db_err)
        dependencies["database"] = {"status": "unreachable", "error": "Database service unavailable"}
        db_status = "unreachable"
        is_ready = False

    # 2. Check Database Migrations Status
    try:
        from migrations.runner import get_migration_status
        statuses = await asyncio.to_thread(get_migration_status)
        unapplied = [s.version for s in statuses if not s.applied]
        mismatches = [s.version for s in statuses if s.applied and not s.checksum_valid]
        dependencies["migrations"] = {
            "status": "ok" if (not unapplied and not mismatches) else "pending_or_diverged",
            "total": len(statuses),
            "unapplied": unapplied,
            "mismatches": mismatches,
        }
        if mismatches:
            is_ready = False
    except Exception as mig_err:
        logger.error("[READINESS] Migration status check failed: %s", mig_err)
        dependencies["migrations"] = {"status": "check_failed", "error": "Migration status check failed"}

    # 3. Check Gemini API Key configuration
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    dependencies["gemini_api"] = {
        "status": "configured" if bool(gemini_key and not gemini_key.startswith("your_")) else "unconfigured"
    }

    # 4. Check Dense Embedding Provider Readiness (Safe, Non-Blocking)
    try:
        from online.phase8_retrieval.dense_search import probe_dense_embedding_readiness
        from online.phase8_retrieval.config import RetrievalConfig

        dense_probe = await asyncio.to_thread(probe_dense_embedding_readiness, RetrievalConfig())
        dependencies["dense_embedding"] = dense_probe
    except Exception as emb_err:
        dependencies["dense_embedding"] = {"status": "UNAVAILABLE", "ready": False, "error": str(emb_err)}

    # 5. Check Local Reranker Readiness (Safe, Non-Blocking)
    try:
        from online.phase9_reranker.reranker import probe_reranker_readiness
        from online.phase9_reranker.config import RerankerConfig

        rerank_probe = await asyncio.to_thread(probe_reranker_readiness, RerankerConfig())
        dependencies["reranker"] = rerank_probe
    except Exception as rk_err:
        dependencies["reranker"] = {"status": "UNAVAILABLE", "ready": False, "error": str(rk_err)}

    status_code = 200 if is_ready else 503
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "ready" if is_ready else "unhealthy",
            "ready": is_ready,
            "database": db_status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dependencies": dependencies,
        },
    )


class ThreadSafeStreamBridge:
    """
    Thread-safe bounded bridge between generator worker thread and FastAPI async SSE stream.
    Applies physical backpressure on the producer thread and supports clean cancellation.
    """
    def __init__(self, maxsize: int = 30) -> None:
        self.sync_queue = queue.Queue(maxsize=maxsize)
        self.stop_event = threading.Event()

    def put_token(self, token: str) -> bool:
        """Puts token into bounded queue; blocks if full until consumer drains items (backpressure)."""
        while not self.stop_event.is_set():
            try:
                self.sync_queue.put(("token", token), timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def put_error(self, err: str) -> None:
        try:
            self.sync_queue.put(("error", err), timeout=0.5)
        except Exception:
            pass

    def put_eof(self) -> None:
        try:
            self.sync_queue.put(("eof", None), timeout=0.5)
        except Exception:
            pass

    def cancel(self) -> None:
        self.stop_event.set()
        # Drain items to unblock any producer threads waiting on queue.put
        while not self.sync_queue.empty():
            try:
                self.sync_queue.get_nowait()
            except Exception:
                break

    async def get_item(self, timeout: float = 0.2) -> Optional[Tuple[str, Any]]:
        try:
            return await asyncio.to_thread(self.sync_queue.get, timeout=timeout)
        except queue.Empty:
            return None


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


class RequestResourceGuard:
    """
    Guarantees exactly-once semaphore and concurrency counter management
    across all exit scenarios: normal return, timeout, client disconnect, or exception.
    """
    def __init__(self, semaphore: asyncio.Semaphore, request_id: str):
        self.semaphore = semaphore
        self.request_id = request_id
        self.in_waiting = False
        self.in_active = False
        self.acquired_semaphore = False
        self._lock = threading.Lock()

    def enter_waiting(self) -> None:
        global _WAITING_REQUESTS
        with self._lock:
            if not self.in_waiting:
                _WAITING_REQUESTS += 1
                self.in_waiting = True

    def exit_waiting(self) -> None:
        global _WAITING_REQUESTS
        with self._lock:
            if self.in_waiting:
                _WAITING_REQUESTS -= 1
                self.in_waiting = False

    def enter_active(self) -> None:
        global _ACTIVE_REQUESTS
        with self._lock:
            if not self.in_active:
                _ACTIVE_REQUESTS += 1
                self.in_active = True

    def exit_active(self) -> None:
        global _ACTIVE_REQUESTS
        with self._lock:
            if self.in_active:
                _ACTIVE_REQUESTS -= 1
                self.in_active = False

    def mark_semaphore_acquired(self) -> None:
        with self._lock:
            self.acquired_semaphore = True

    def release_semaphore(self) -> None:
        with self._lock:
            if self.acquired_semaphore:
                self.semaphore.release()
                self.acquired_semaphore = False

    def release_all(self) -> None:
        """Idempotently releases all held counters and semaphore permits."""
        self.exit_waiting()
        self.exit_active()
        self.release_semaphore()


# Shared Controller Singleton
_CONTROLLER = None

def get_controller():
    global _CONTROLLER
    if _CONTROLLER is None:
        _CONTROLLER = get_default_config()
        if hasattr(_CONTROLLER, "phase10"):
            gen_model = os.getenv("GEMINI_GENERATION_MODEL", "gemini-3.6-flash")
            eval_model = os.getenv("GEMINI_EVAL_MODEL", "gemini-3.6-flash")
            _CONTROLLER.phase10.generator_model = gen_model
            _CONTROLLER.phase10.eval_model = eval_model
    return _CONTROLLER


# -----------------------------------------------------------------------------
# ASYNC STREAMING GENERATOR THROUGH ALL 4 ONLINE PHASES
# -----------------------------------------------------------------------------
async def async_phase10_pipeline_stream(
    query: str,
    tenant_id: str = "nepal_ai_corp",
    request: Optional[Request] = None,
    budget: Optional[RequestBudgetConfig] = None,
    request_id: Optional[str] = None,
    queue_wait_ms: float = 0.0,
    session_id: Optional[str] = None,
    principal_id: Optional[str] = None,
    session_data: Optional[Any] = None,
) -> AsyncGenerator[str, None]:
    """
    Executes Phase 7, 8, 9, 10 sequentially, yielding SSE events with
    bounded memory, backpressure, cancellation on disconnect, multi-turn sessions, and honest degradation.
    """
    controller = get_controller()
    session = controller.create_session(tenant_id=tenant_id)
    t_start = time.perf_counter()
    active_budget = budget or _DEFAULT_BUDGET
    req_id = request_id or f"req_{int(time.time() * 1000)}_{os.urandom(4).hex()}"
    active_principal = principal_id or f"principal_{tenant_id}"
    store = get_session_store()
    active_session_data = session_data
    tokens_emitted_count = 0

    def sse(event: str, data: Dict[str, Any]) -> str:
        return format_sse_event(event, data)

    # If session_id provided but session_data not preloaded, fetch and validate
    if session_id and not active_session_data and store:
        try:
            active_session_data = await asyncio.to_thread(
                store.get_session,
                session_id=session_id,
                tenant_id=tenant_id,
                principal_id=active_principal,
            )
            if not active_session_data:
                yield sse("error", {"status": "failed", "error": f"Session '{session_id}' not found.", "request_id": req_id})
                return
        except SessionOwnershipError:
            yield sse("error", {"status": "failed", "error": f"Forbidden: Session '{session_id}' ownership mismatch.", "request_id": req_id})
            return
        except SessionExpiredError:
            yield sse("error", {"status": "failed", "error": f"Session '{session_id}' has expired.", "request_id": req_id})
            return

    # Check corpus version staleness
    active_corpus_ver = active_session_data.corpus_version if active_session_data else "initial"
    if hasattr(session, "_cache_manager") and session._cache_manager:
        try:
            cv = session._cache_manager.get_tenant_corpus_version(tenant_id)
            if cv:
                active_corpus_ver = cv
        except Exception:
            pass

    session_stale = False
    if active_session_data:
        session_stale = (active_corpus_ver != active_session_data.corpus_version)
        session.chat_history = [
            {"role": m.role, "content": m.content}
            for m in active_session_data.messages
            if not (session_stale and m.role == "assistant")
        ]
        yield sse("session", {
            "session_id": session_id,
            "turn_index": active_session_data.turn_count,
            "session_stale": session_stale,
            "corpus_version": active_session_data.corpus_version,
            "is_multiturn": True,
        })
        await asyncio.sleep(0.005)

    # 1. Enforce query length budget
    if len(query) > active_budget.max_query_length:
        yield sse("error", {
            "status": "failed",
            "error": f"Query exceeds maximum allowed budget ({active_budget.max_query_length} characters).",
            "request_id": req_id,
        })
        return

    channels_requested = ["dense", "sparse", "graph"]
    channels_executed = []
    channels_unavailable = []
    retrieval_mode = "hybrid"
    is_degraded = False
    degraded_reason = None
    timed_out = False
    cancelled = False

    lat7 = 0.0
    lat8 = 0.0
    lat9 = 0.0

    try:
        # ---------------------------------------------------------------------
        # PHASE 6.9: PRE-RETRIEVAL SEMANTIC CACHE LOOKUP
        # Multi-turn requests or active sessions bypass single-turn semantic cache
        # ---------------------------------------------------------------------
        if (
            hasattr(session, "_cache_manager")
            and session._cache_manager
            and not session_id
            and not session.chat_history
        ):
            try:
                cached_result = await asyncio.wait_for(
                    asyncio.to_thread(session._cache_manager.lookup, query=query, tenant_id=tenant_id),
                    timeout=2.0,
                )
                if cached_result:
                    bundle_dict, hit_type, sim = cached_result
                    tot_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                    yield sse("status", {
                        "phase": 6.9,
                        "message": f"Phase 6.9 Cache HIT ({hit_type}, sim={sim:.4f})! Sub-15ms bypass of Phases 7-10 ({tot_ms}ms)",
                        "cached": True,
                        "hit_type": hit_type,
                        "similarity": sim,
                    })
                    await asyncio.sleep(0.01)

                    answer_text = bundle_dict.get("answer", "")
                    chunk_size = 8
                    for i in range(0, len(answer_text), chunk_size):
                        if request and await request.is_disconnected():
                            return
                        yield sse("token", {"token": answer_text[i:i + chunk_size]})
                        await asyncio.sleep(0.005)

                    telem = bundle_dict.get("telemetry", {})
                    telem["cached"] = True
                    telem["cache_hit_type"] = hit_type
                    telem["cache_similarity"] = sim
                    telem["total_latency_ms"] = tot_ms
                    telem["request_id"] = req_id
                    telem["queue_wait_ms"] = queue_wait_ms
                    telem["retrieval_mode"] = "cached"

                    yield sse("done", {
                        "status": "complete",
                        "answer": answer_text,
                        "citations": bundle_dict.get("citations", []),
                        "retrieved_chunks": bundle_dict.get("retrieved_chunks", []),
                        "grounding": bundle_dict.get("grounding", {}),
                        "is_refusal": bundle_dict.get("is_refusal", False),
                        "response_class": bundle_dict.get("response_class", "grounded_answer"),
                        "evaluation": bundle_dict.get("evaluation", {}),
                        "telemetry": telem,
                        "total_latency_ms": tot_ms,
                        "intent": "cached_query",
                        "request_id": req_id,
                    })
                    return
            except Exception as c_err:
                logger.warning(f"[{req_id}] Cache lookup bypassed: {c_err}")

        # ---------------------------------------------------------------------
        # PHASE 7: QUERY OPTIMIZATION
        # ---------------------------------------------------------------------
        yield sse("status", {
            "phase": 7,
            "message": "Phase 7: Understanding intent and optimizing query...",
        })
        await asyncio.sleep(0.01)

        t0 = time.perf_counter()
        try:
            opt_bundle = await asyncio.wait_for(
                asyncio.to_thread(
                    session._p7.optimize_query,
                    user_query=query,
                    chat_history=session.chat_history,
                    tenant_id=tenant_id,
                ),
                timeout=active_budget.optimizer_timeout_s,
            )
        except Exception as opt_err:
            logger.warning(f"[{req_id}] Query optimization timeout/error: {opt_err}. Falling back to raw query.")
            is_degraded = True
            degraded_reason = f"optimizer_fallback: {type(opt_err).__name__}"

            class _FallbackOptBundle:
                def __init__(self, t_id: str, q: str):
                    self.intent = "SEARCH"
                    self.rewritten_query = q
                    self.sub_queries = [q]
                    self.target_entities = []
                    self.metadata_filters = {}
                    self.tenant_id = t_id
                def is_short_circuit(self): return False

            opt_bundle = _FallbackOptBundle(tenant_id, query)

        lat7 = round((time.perf_counter() - t0) * 1000.0, 2)

        yield sse("status", {
            "phase": 7,
            "message": f"Phase 7 complete: Intent='{getattr(opt_bundle, 'intent', 'SEARCH')}', Rewritten='{getattr(opt_bundle, 'rewritten_query', query)}' ({lat7}ms)",
            "intent": getattr(opt_bundle, "intent", "SEARCH"),
            "rewritten_query": getattr(opt_bundle, "rewritten_query", query),
        })
        await asyncio.sleep(0.01)

        # Handle Chitchat / Out of Scope short circuit
        if hasattr(opt_bundle, "is_short_circuit") and opt_bundle.is_short_circuit():
            direct = getattr(opt_bundle, "direct_response", None) or "Hello! How can I assist you today?"
            yield sse("status", {"phase": 10, "message": "Phase 10: Generating direct response..."})
            for char in direct:
                if request and await request.is_disconnected():
                    return
                yield sse("token", {"token": char})
                await asyncio.sleep(0.005)

            new_version = active_session_data.version if active_session_data else None
            turn_idx = active_session_data.turn_count if active_session_data else None
            if session_id and active_session_data and store:
                try:
                    updated = await asyncio.to_thread(
                        store.append_turn,
                        session_id=session_id,
                        tenant_id=tenant_id,
                        principal_id=active_principal,
                        expected_version=active_session_data.version,
                        user_query=query,
                        assistant_answer=direct,
                        citations=[],
                        current_corpus_version=active_corpus_ver,
                    )
                    new_version = updated.version
                    turn_idx = updated.turn_count
                except Exception as ex:
                    logger.warning(f"Failed to append chitchat turn: {ex}")

            try:
                from .generator import is_refusal_response
            except ImportError:
                from generator import is_refusal_response
            is_ref = is_refusal_response(direct)

            yield sse("done", {
                "status": "complete",
                "answer": direct,
                "citations": [],
                "is_refusal": is_ref,
                "response_class": "refusal" if is_ref else "chitchat",
                "session_id": session_id,
                "turn_index": turn_idx,
                "session_stale": session_stale,
                "evaluation": {
                    "faithfulness_score": 1.0,
                    "answer_relevance_score": 1.0,
                    "context_relevance_score": 1.0,
                    "passed_quality_gate": not is_ref,
                    "quality_state": "refusal" if is_ref else "passed",
                    "evaluator_available": False,
                    "reasoning": "Safe refusal triggered due to out-of-scope query." if is_ref else "Conversational / Chitchat direct response.",
                },
                "telemetry": {
                    "request_id": req_id,
                    "queue_wait_ms": queue_wait_ms,
                    "optimizer_latency_ms": lat7,
                    "retrieval_latency_ms": 0.0,
                    "dense_latency_ms": 0.0,
                    "sparse_latency_ms": 0.0,
                    "graph_latency_ms": 0.0,
                    "rerank_latency_ms": 0.0,
                    "generation_latency_ms": 0.0,
                    "eval_latency_ms": 0.0,
                    "total_latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                    "channels_requested": ["direct"],
                    "channels_executed": ["direct"],
                    "channels_unavailable": [],
                    "retrieval_mode": "short_circuit",
                    "is_degraded": False,
                    "timed_out": False,
                    "cancelled": False,
                    "valid_citation_count": 0,
                    "rejected_citation_count": 0,
                    "quality_state": "passed",
                    "evaluator_available": False,
                    "session_id": session_id,
                    "is_multiturn": bool(session_id),
                    "turn_index": turn_idx,
                    "history_turns_used": len(session.chat_history),
                    "session_stale": session_stale,
                    "session_version": new_version,
                },
                "total_latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                "intent": getattr(opt_bundle, "intent", "CHITCHAT"),
                "request_id": req_id,
            })
            return

        # ---------------------------------------------------------------------
        # PHASE 8: HYBRID RETRIEVAL (DENSE + SPARSE + RRF)
        # ---------------------------------------------------------------------
        if request and await request.is_disconnected():
            logger.info(f"[{req_id}] Client disconnected before Phase 8 retrieval. Aborting.")
            return

        if (time.perf_counter() - t_start) >= active_budget.total_request_timeout_s:
            yield sse("error", {
                "status": "timeout",
                "error": f"Gateway Timeout: Total request execution deadline ({active_budget.total_request_timeout_s}s) exceeded.",
                "request_id": req_id,
            })
            return

        yield sse("status", {
            "phase": 8,
            "message": f"Phase 8: Hybrid retrieval from PostgreSQL '{session.tenant_id}'...",
        })
        await asyncio.sleep(0.01)

        t0 = time.perf_counter()
        candidates = []
        try:
            if hasattr(session._p8, "async_retrieve"):
                candidates = await asyncio.wait_for(
                    session._p8.async_retrieve(
                        query_bundle=opt_bundle,
                        top_k=20,
                        rrf_k=60,
                    ),
                    timeout=active_budget.retrieval_timeout_s,
                )
            else:
                candidates = await asyncio.wait_for(
                    asyncio.to_thread(
                        session._p8.retrieve,
                        query_bundle=opt_bundle,
                        top_k=20,
                        rrf_k=60,
                    ),
                    timeout=active_budget.retrieval_timeout_s,
                )
        except Exception as ret_err:
            logger.error(f"[{req_id}] Retrieval channel failed: {ret_err}")
            is_degraded = True
            degraded_reason = f"database_unavailable: {type(ret_err).__name__}"
            channels_unavailable = ["dense_pgvector", "sparse_fts"]
            retrieval_mode = "failed"
            lat8 = round((time.perf_counter() - t0) * 1000.0, 2)

            yield sse("status", {
                "phase": 8,
                "message": f"Phase 8 database unavailable; safe refusal enforced ({lat8}ms)",
                "degraded": True,
            })
            try:
                from online.phase10.generator import STANDARD_REFUSAL_MESSAGE
            except ImportError:
                try:
                    from generator import STANDARD_REFUSAL_MESSAGE
                except ImportError:
                    from phase10.generator import STANDARD_REFUSAL_MESSAGE
            yield sse("done", {
                "status": "complete",
                "answer": "The document search service is temporarily unavailable due to a database connection issue. Please retry your query shortly.",
                "citations": [],
                "retrieved_chunks": [],
                "grounding": {
                    "is_grounded": False,
                    "refusal_enforced": True,
                    "refusal_type": "dependency_failure",
                    "valid_citations_count": 0,
                    "rejected_citations_count": 0,
                    "has_sufficient_context": False,
                    "output_cleanliness_status": "clean",
                    "is_clean": True,
                    "total_factual_claims": 0,
                    "cited_factual_claims": 0,
                    "uncited_factual_claims": 0,
                    "validation_failure_reasons": ["Primary database unavailable"],
                },
                "is_refusal": True,
                "response_class": "dependency_failure",
                "evaluation": {
                    "passed_quality_gate": False,
                    "quality_state": "unavailable",
                    "evaluator_available": False,
                    "failure_reasons": ["Primary database unavailable"],
                    "reasoning": "Database retrieval channel failure.",
                },
                "telemetry": {
                    "request_id": req_id,
                    "queue_wait_ms": queue_wait_ms,
                    "optimizer_latency_ms": lat7,
                    "retrieval_latency_ms": lat8,
                    "dense_latency_ms": 0.0,
                    "sparse_latency_ms": 0.0,
                    "graph_latency_ms": 0.0,
                    "rerank_latency_ms": 0.0,
                    "generation_latency_ms": 0.0,
                    "eval_latency_ms": 0.0,
                    "total_latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                    "channels_requested": channels_requested,
                    "channels_executed": [],
                    "channels_unavailable": channels_unavailable,
                    "retrieval_mode": "failed",
                    "is_degraded": True,
                    "degraded_reason": degraded_reason,
                    "timed_out": False,
                    "cancelled": False,
                    "valid_citation_count": 0,
                    "rejected_citation_count": 0,
                    "quality_state": "unavailable",
                    "evaluator_available": False,
                },
                "total_latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                "request_id": req_id,
            })
            return

        lat8 = round((time.perf_counter() - t0) * 1000.0, 2)

        # Inspect retrieval stats
        r_stats = getattr(candidates, "retrieval_stats", None)
        dense_lat = 0.0
        sparse_lat = 0.0
        graph_lat = 0.0
        dense_cnt = 0
        sparse_cnt = 0
        graph_cnt = 0
        init_dense_cnt = 0
        init_sparse_cnt = 0
        init_graph_cnt = 0
        meta_filtered_cnt = 0
        fb_dense_cnt = 0
        fb_sparse_cnt = 0
        fb_graph_cnt = 0
        fb_used = False
        fb_reason = None
        active_filters = {}
        relaxed_filters = {}
        retrieval_mode_before_fb = "hybrid"
        subquery_diag = []

        if r_stats:
            dense_lat = r_stats.dense_latency_ms
            sparse_lat = r_stats.sparse_latency_ms
            graph_lat = getattr(r_stats, "graph_latency_ms", 0.0)
            dense_cnt = r_stats.dense_candidates_count
            sparse_cnt = r_stats.sparse_candidates_count
            graph_cnt = r_stats.graph_candidates_count
            init_dense_cnt = r_stats.initial_dense_candidates_count
            init_sparse_cnt = r_stats.initial_sparse_candidates_count
            init_graph_cnt = r_stats.initial_graph_candidates_count
            meta_filtered_cnt = r_stats.metadata_filtered_candidates_count
            fb_dense_cnt = r_stats.fallback_dense_candidates_count
            fb_sparse_cnt = r_stats.fallback_sparse_candidates_count
            fb_graph_cnt = r_stats.fallback_graph_candidates_count
            fb_used = r_stats.fallback_triggered or r_stats.fallback_used
            fb_reason = r_stats.fallback_reason
            active_filters = dict(r_stats.active_metadata_filters_before_fallback)
            relaxed_filters = dict(r_stats.relaxed_metadata_filters_after_fallback)
            retrieval_mode_before_fb = r_stats.retrieval_mode_before_fallback
            retrieval_mode = r_stats.retrieval_mode
            subquery_diag = list(r_stats.subquery_telemetry)

            if r_stats.dense_available:
                channels_executed.append("dense")
            else:
                channels_unavailable.append("dense_pgvector")
                is_degraded = True
                degraded_reason = r_stats.channel_degraded_reason or "dense_embedding_unavailable"
            if r_stats.sparse_available:
                channels_executed.append("sparse")
            else:
                channels_unavailable.append("sparse_fts")
                is_degraded = True
                degraded_reason = r_stats.channel_degraded_reason or "sparse_search_unavailable"
        else:
            channels_executed = ["dense", "sparse"]

        yield sse("status", {
            "phase": 8,
            "message": f"Phase 8 complete: Retrieved {len(candidates)} candidates ({lat8}ms)",
            "candidate_count": len(candidates),
            "retrieval_mode": retrieval_mode,
        })
        await asyncio.sleep(0.01)

        # ---------------------------------------------------------------------
        # PHASE 9: CROSS-ENCODER RERANKING & CONTEXT BUDGETING
        # ---------------------------------------------------------------------
        if request and await request.is_disconnected():
            logger.info(f"[{req_id}] Client disconnected before Phase 9 reranking. Aborting.")
            return

        if (time.perf_counter() - t_start) >= active_budget.total_request_timeout_s:
            yield sse("error", {
                "status": "timeout",
                "error": f"Gateway Timeout: Total request execution deadline ({active_budget.total_request_timeout_s}s) exceeded.",
                "request_id": req_id,
            })
            return

        yield sse("status", {
            "phase": 9,
            "message": "Phase 9: Cross-Encoder reranking (FlashRank CPU) & context assembly...",
        })
        await asyncio.sleep(0.01)

        t0 = time.perf_counter()
        rerank_err = None
        reranker_status = "executed"
        reranker_fallback_used = False
        reranker_fallback_reason = None
        try:
            context_bundle = await asyncio.wait_for(
                asyncio.to_thread(
                    session._p9.rerank_and_assemble,
                    query=getattr(opt_bundle, "rewritten_query", query),
                    candidates=candidates,
                    max_context_tokens=active_budget.max_context_tokens,
                    top_n=7,
                    score_threshold=0.0001,
                    tenant_id=tenant_id,
                ),
                timeout=active_budget.rerank_timeout_s,
            )
        except Exception as err_ex:
            rerank_err = err_ex
            reranker_status = "fallback"
            reranker_fallback_used = True
            reranker_fallback_reason = f"reranker_unavailable: {type(rerank_err).__name__}"
            logger.warning(f"[{req_id}] Reranker failed/timed out: {rerank_err}. Degraded to RRF candidate order.")
            is_degraded = True
            degraded_reason = f"reranker_unavailable: {type(rerank_err).__name__}"
            fb_used = True
            fb_reason = str(rerank_err)
            try:
                scored = []
                for idx, cand in enumerate(candidates):
                    rrf_score = getattr(cand, "rrf_score", 1.0 / (60.0 + idx + 1))
                    sim_score = getattr(cand, "dense_score", None)
                    score = float(sim_score) if sim_score is not None else float(rrf_score * 30.0)
                    scored.append((cand, max(0.0, min(1.0, score)), idx + 1))
                assembler = getattr(session._p9, "assembler", None)
                if assembler:
                    context_bundle = assembler.assemble(
                        scored_candidates=scored,
                        max_context_tokens=active_budget.max_context_tokens,
                        top_n=7,
                        score_threshold=0.0,
                        latency_ms=0.0,
                        tenant_id=tenant_id,
                        allow_deliberate_fallback=True,
                    )
                else:
                    raise rerank_err
            except Exception as asm_err:
                logger.error(f"[{req_id}] Direct streaming fallback assembler failed: {asm_err}")
                try:
                    from online.phase9_reranker.context_assembler import ContextAssemblyBundle, EvidenceItem, RerankedChunk
                except ImportError:
                    from context_assembler import ContextAssemblyBundle, EvidenceItem, RerankedChunk
                import hashlib
                fallback_chunks = candidates[:5]
                blocks = []
                ev_items = []
                ev_map = {}
                rc_items = []
                for idx, c in enumerate(fallback_chunks):
                    ev_id = f"EV-{idx+1}"
                    raw_doc = getattr(c, "doc_id", "unknown")
                    doc = str(raw_doc) if isinstance(raw_doc, str) else "unknown"
                    raw_page = getattr(c, "page", None)
                    page = raw_page if isinstance(raw_page, int) else None
                    page_str = str(page) if page is not None else "N/A"
                    raw_sec = getattr(c, "section", None)
                    sec = str(raw_sec) if isinstance(raw_sec, str) else "General"
                    raw_text = getattr(c, "text", "")
                    text = str(raw_text).strip() if isinstance(raw_text, str) else ""
                    raw_chunk_id = getattr(c, "chunk_id", None)
                    chunk_id = str(raw_chunk_id) if isinstance(raw_chunk_id, str) else f"chk_{idx}"
                    hdr = f"[EVIDENCE: {ev_id} | DOC: {doc} | PAGE: {page_str} | SECTION: {sec}]"
                    blk = f"{hdr}\n{text}\n--------------------------------------------------"
                    blocks.append(blk)
                    ev_item = EvidenceItem(
                        evidence_id=ev_id,
                        tenant_id=str(tenant_id or "default").strip(),
                        doc_id=doc,
                        chunk_id=chunk_id,
                        page=page,
                        section=sec,
                        source_text=text,
                        source_hash=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
                    )
                    ev_items.append(ev_item)
                    ev_map[ev_id] = ev_item
                    rc_items.append(
                        RerankedChunk(
                            doc_id=doc,
                            chunk_id=chunk_id,
                            text=text,
                            rerank_score=0.5,
                            original_rrf_rank=idx + 1,
                            token_count=len(text.split()),
                            page=page,
                            section=sec,
                            is_fallback=True,
                        )
                    )

                context_bundle = ContextAssemblyBundle(
                    reranked_chunks=rc_items,
                    assembled_context="\n\n".join(blocks),
                    evidence_items=ev_items,
                    evidence_map=ev_map,
                    total_tokens_used=sum(len(getattr(c, "text", "").split()) for c in fallback_chunks),
                    tokens_remaining=active_budget.max_context_tokens,
                    has_sufficient_context=bool(fallback_chunks),
                    is_degraded_state=True,
                    fallback_admitted=True,
                    admission_mode="fallback",
                    rejection_reason=f"reranker_fallback: {type(rerank_err).__name__}",
                )

        if rerank_err is None:
            reranker_instance = getattr(session._p9, "reranker", None)
            if reranker_instance and getattr(reranker_instance, "last_fallback_used", False):
                reranker_status = "fallback"
                reranker_fallback_used = True
                reranker_fallback_reason = getattr(reranker_instance, "last_degraded_reason", None) or "reranker_fallback_active"

        if getattr(context_bundle, "fallback_admitted", False) or getattr(context_bundle, "is_degraded_state", False):
            if reranker_fallback_used:
                fb_used = True
                fb_reason = reranker_fallback_reason or getattr(context_bundle, "rejection_reason", None)
                is_degraded = True
                degraded_reason = reranker_fallback_reason or getattr(context_bundle, "rejection_reason", None)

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
        # CONTEXT ADMISSION GATE (REQUIREMENT 6)
        # Do not begin emitting answer tokens until the pipeline has admitted grounded context.
        # ---------------------------------------------------------------------
        has_sufficient_context = bool(getattr(context_bundle, "has_sufficient_context", False))
        assembled_context = (getattr(context_bundle, "assembled_context", "") or "").strip()
        defense_action = getattr(context_bundle, "defense_action", "none")
        is_injection_refused = (defense_action == "refused")

        retrieved_chunks_provenance = [
            {
                "evidence_id": getattr(c, "evidence_id", f"EV-{i+1}"),
                "chunk_id": getattr(c, "chunk_id", None),
                "doc_id": getattr(c, "doc_id", "unknown"),
                "doc_name": getattr(c, "doc_name", None) or getattr(c, "document_name", None) or getattr(c, "doc_id", "unknown"),
                "document_name": getattr(c, "document_name", None) or getattr(c, "doc_name", None) or getattr(c, "doc_id", "unknown"),
                "page": getattr(c, "page", None),
                "section": getattr(c, "section", None),
                "rerank_score": getattr(c, "rerank_score", None),
                "original_rrf_rank": getattr(c, "original_rrf_rank", None),
                "is_fallback": getattr(c, "is_fallback", False),
            }
            for i, c in enumerate(getattr(context_bundle, "reranked_chunks", []))
        ]

        if not has_sufficient_context or not assembled_context or is_injection_refused:
            logger.info(
                f"[{req_id}] Insufficient admitted context or injection defense active "
                f"(has_context={has_sufficient_context}, defense={defense_action}). "
                f"Suppressing answer tokens and returning safe grounded refusal."
            )
            try:
                from online.phase10.generator import STANDARD_REFUSAL_MESSAGE
                from online.phase10.schemas import DeterministicGroundingResult
            except ImportError:
                from generator import STANDARD_REFUSAL_MESSAGE
                from schemas import DeterministicGroundingResult

            refusal_reason = "prompt_injection_refusal" if is_injection_refused else "valid_insufficient_evidence"
            clean_answer = STANDARD_REFUSAL_MESSAGE

            yield sse("status", {
                "phase": 10,
                "message": "Phase 10: Insufficient admitted evidence in tenant corpus; returning safe refusal.",
                "refusal": True,
            })

            grounding_res = DeterministicGroundingResult(
                has_sufficient_context=False,
                is_grounded=True,
                refusal_enforced=True,
                refusal_type=refusal_reason,
                is_clean=True,
                output_cleanliness_status="clean",
                total_factual_claims=0,
                cited_factual_claims=0,
                uncited_factual_claims=0,
                validation_failure_reasons=[f"Context unadmitted ({refusal_reason})"],
            )

            eval_payload = {
                "faithfulness_score": 1.0,
                "answer_relevance_score": 1.0,
                "context_relevance_score": 0.0,
                "passed_quality_gate": False,
                "quality_state": "refusal",
                "evaluator_available": False,
                "failure_reasons": ["Grounded context unadmitted."],
                "reasoning": "Safe refusal enforced due to missing evidence or prompt injection.",
            }

            total_lat = round((time.perf_counter() - t_start) * 1000.0, 2)
            yield sse("done", {
                "status": "complete",
                "answer": clean_answer,
                "citations": [],
                "retrieved_chunks": retrieved_chunks_provenance,
                "grounding": (
                    grounding_res.model_dump()
                    if hasattr(grounding_res, "model_dump")
                    else grounding_res.__dict__
                ),
                "is_refusal": True,
                "response_class": "valid_refusal",
                "evaluation": eval_payload,
                "session_id": session_id,
                "turn_index": active_session_data.turn_count if active_session_data else None,
                "session_stale": session_stale,
                "telemetry": {
                    "request_id": req_id,
                    "queue_wait_ms": queue_wait_ms,
                    "optimizer_latency_ms": lat7,
                    "retrieval_latency_ms": lat8,
                    "dense_latency_ms": dense_lat,
                    "sparse_latency_ms": sparse_lat,
                    "graph_latency_ms": 0.0,
                    "rerank_latency_ms": lat9,
                    "reranker_status": reranker_status,
                    "reranker_fallback_used": reranker_fallback_used,
                    "reranker_fallback_reason": reranker_fallback_reason,
                    "generation_latency_ms": 0.0,
                    "eval_latency_ms": 0.0,
                    "total_latency_ms": total_lat,
                    "channels_requested": channels_requested,
                    "channels_executed": channels_executed,
                    "channels_unavailable": channels_unavailable,
                    "retrieval_mode": retrieval_mode,
                    "retrieval_mode_before_fallback": retrieval_mode_before_fb,
                    "dense_candidate_count": dense_cnt,
                    "sparse_candidate_count": sparse_cnt,
                    "graph_candidate_count": graph_cnt,
                    "fused_candidate_count": len(candidates),
                    "retained_candidate_count": retained,
                    "fallback_used": fb_used,
                    "fallback_reason": fb_reason,
                    "is_degraded": is_degraded,
                    "degraded_reason": degraded_reason or ("prompt_injection_refusal" if is_injection_refused else "insufficient_context"),
                    "timed_out": False,
                    "cancelled": False,
                    "valid_citation_count": 0,
                    "rejected_citation_count": 0,
                    "quality_state": "refusal",
                    "evaluator_available": False,
                    "session_id": session_id,
                    "is_multiturn": bool(session_id),
                    "turn_index": active_session_data.turn_count if active_session_data else None,
                    "history_turns_used": len(session.chat_history),
                    "session_stale": session_stale,
                },
                "total_latency_ms": total_lat,
                "request_id": req_id,
            })
            return

        # ---------------------------------------------------------------------
        # PHASE 10: ASYNC STREAMED GROUNDED GENERATION (BACKPRESSURE BRIDGE)
        # ---------------------------------------------------------------------
        yield sse("status", {
            "phase": 10,
            "message": "Phase 10: Streaming grounded response from Gemini...",
        })
        await asyncio.sleep(0.01)

        if request and await request.is_disconnected():
            logger.info(f"[{req_id}] Client disconnected before Phase 10 generator invocation. Aborting.")
            return

        bridge = ThreadSafeStreamBridge(maxsize=active_budget.stream_queue_maxsize)

        def stream_worker():
            try:
                for chunk_text in session.generator.generate_stream(
                    query=getattr(opt_bundle, "rewritten_query", query),
                    context_bundle=context_bundle,
                    chat_history=session.chat_history,
                    stop_event=bridge.stop_event,
                ):
                    if bridge.stop_event.is_set():
                        break
                    bridge.put_token(chunk_text)
            except Exception as ex:
                logger.warning(f"[{req_id}] Generation stream worker error: {ex}")
                bridge.put_error("The AI generation service is temporarily unavailable. Please retry your query shortly.")
            finally:
                bridge.put_eof()

        loop = asyncio.get_running_loop()
        worker_future = loop.run_in_executor(None, stream_worker)

        full_answer_parts: List[str] = []
        t_stream_start = time.perf_counter()

        try:
            while True:
                # Client disconnect detection
                if request and await request.is_disconnected():
                    logger.info(f"[{req_id}] Client disconnected during SSE streaming. Aborting generator.")
                    bridge.cancel()
                    cancelled = True
                    return

                # Stream total duration and overall request deadline
                elapsed_total = time.perf_counter() - t_start
                if elapsed_total > active_budget.total_request_timeout_s or (time.perf_counter() - t_stream_start) > active_budget.max_stream_duration_s:
                    logger.warning(f"[{req_id}] Total request execution deadline ({active_budget.total_request_timeout_s}s) exceeded.")
                    bridge.cancel()
                    timed_out = True
                    if tokens_emitted_count == 0:
                        yield sse("error", {
                            "status": "timeout",
                            "error_type": "generation_timeout",
                            "error": f"Gateway Timeout: Generation exceeded stream budget ({active_budget.max_stream_duration_s}s).",
                            "request_id": req_id,
                            "tokens_emitted": 0,
                            "fallback_available": True,
                        })
                    else:
                        yield sse("error", {
                            "status": "degraded_stream_interrupted",
                            "error_type": "generation_timeout",
                            "error": "Streaming generation interrupted due to execution timeout.",
                            "request_id": req_id,
                            "tokens_emitted": tokens_emitted_count,
                            "partial": True,
                        })
                    return

                item = await bridge.get_item(timeout=0.1)
                if item is None:
                    continue
                item_type, val = item
                if item_type == "eof":
                    break
                elif item_type == "error":
                    if tokens_emitted_count == 0:
                        yield sse("error", {
                            "status": "failed",
                            "error_type": "generation_failure",
                            "error": val or "The AI generation service is temporarily unavailable. Please retry your query shortly.",
                            "request_id": req_id,
                            "tokens_emitted": 0,
                            "fallback_available": True,
                        })
                    else:
                        yield sse("error", {
                            "status": "degraded_stream_interrupted",
                            "error_type": "generation_failure",
                            "error": "Streaming generation interrupted due to upstream service failure.",
                            "request_id": req_id,
                            "tokens_emitted": tokens_emitted_count,
                            "partial": True,
                        })
                    return
                elif item_type == "token":
                    tokens_emitted_count += 1
                    full_answer_parts.append(val)
                    yield sse("token", {"token": val})
                    await asyncio.sleep(0.002)
        finally:
            bridge.cancel()

        full_answer = "".join(full_answer_parts)
        lat10 = round((time.perf_counter() - t_stream_start) * 1000.0, 2)

        # ---------------------------------------------------------------------
        # CITATION VERIFICATION & DETERMINISTIC GROUNDING
        # ---------------------------------------------------------------------
        try:
            from online.phase10.generator import extract_and_verify_citations, is_refusal_response, STANDARD_REFUSAL_MESSAGE
        except ImportError:
            try:
                from generator import extract_and_verify_citations, is_refusal_response, STANDARD_REFUSAL_MESSAGE
            except ImportError:
                from phase10.generator import extract_and_verify_citations, is_refusal_response, STANDARD_REFUSAL_MESSAGE

        is_refusal = is_refusal_response(full_answer)
        evidence_map = getattr(context_bundle, "evidence_map", {}) or {}
        assembled_context = getattr(context_bundle, "assembled_context", "") or ""

        if is_refusal:
            clean_answer = STANDARD_REFUSAL_MESSAGE
            citations = []
            try:
                from online.phase10.schemas import DeterministicGroundingResult
            except ImportError:
                try:
                    from schemas import DeterministicGroundingResult
                except ImportError:
                    from phase10.schemas import DeterministicGroundingResult
            grounding_res = DeterministicGroundingResult(
                has_sufficient_context=bool(assembled_context),
                is_grounded=True,
                refusal_enforced=True,
                refusal_type="valid_insufficient_evidence",
                is_clean=True,
                output_cleanliness_status="clean",
                total_factual_claims=0,
                cited_factual_claims=0,
                uncited_factual_claims=0,
            )
        else:
            clean_answer, citations, grounding_res = extract_and_verify_citations(
                answer_text=full_answer,
                evidence_map=evidence_map,
                context_text=assembled_context,
            )
            if grounding_res.refusal_enforced:
                is_refusal = True
                clean_answer = STANDARD_REFUSAL_MESSAGE

        session.chat_history.append({"role": "user", "content": query})
        session.chat_history.append({"role": "assistant", "content": clean_answer})

        citations_data = [
            {
                "evidence_id": c.evidence_id,
                "doc_id": c.doc_id,
                "doc_name": getattr(c, "doc_name", None) or getattr(c, "document_name", None) or c.doc_id,
                "document_name": getattr(c, "document_name", None) or getattr(c, "doc_name", None) or c.doc_id,
                "chunk_id": c.chunk_id,
                "page": c.page,
                "section": c.section or "General",
                "quoted_excerpt": c.quoted_excerpt,
                "quoted_snippet": c.quoted_snippet,
                "verified_excerpt": c.quoted_excerpt,
                "verification_state": getattr(c, "verification_state", "verified" if c.is_verified else "unverified"),
                "is_verified": c.is_verified,
            }
            for c in citations
        ]

        retrieved_chunks_provenance = [
            {
                "evidence_id": getattr(c, "evidence_id", f"EV-{i+1}"),
                "chunk_id": getattr(c, "chunk_id", None),
                "doc_id": getattr(c, "doc_id", "unknown"),
                "doc_name": getattr(c, "doc_name", None) or getattr(c, "document_name", None) or getattr(c, "doc_id", "unknown"),
                "document_name": getattr(c, "document_name", None) or getattr(c, "doc_name", None) or getattr(c, "doc_id", "unknown"),
                "page": getattr(c, "page", None),
                "section": getattr(c, "section", None),
                "rerank_score": getattr(c, "rerank_score", None),
                "original_rrf_rank": getattr(c, "original_rrf_rank", None),
                "is_fallback": getattr(c, "is_fallback", False),
            }
            for i, c in enumerate(getattr(context_bundle, "reranked_chunks", []))
        ]

        # ---------------------------------------------------------------------
        # HONEST RAG TRIAD EVALUATION
        # ---------------------------------------------------------------------
        scorecard = None
        eval_lat = 0.0
        if getattr(session, "evaluator", None):
            try:
                scorecard, eval_lat = await asyncio.wait_for(
                    asyncio.to_thread(
                        session.evaluator.evaluate,
                        query=getattr(opt_bundle, "rewritten_query", query),
                        assembled_context=assembled_context,
                        answer=clean_answer,
                        is_refusal=is_refusal,
                        citations=citations,
                        evidence_map=evidence_map,
                        deterministic_validation=grounding_res,
                    ),
                    timeout=active_budget.eval_timeout_s,
                )
            except Exception as e:
                logger.warning(f"[{req_id}] Evaluation in stream timed out/failed: {e}")
                scorecard = None

        total_lat = round((time.perf_counter() - t_start) * 1000.0, 2)

        # ---------------------------------------------------------------------
        # PHASE 6.9 SEMANTIC CACHE (ONLY Genuinely Passed Answers)
        # ---------------------------------------------------------------------
        raw_has_susp = getattr(context_bundle, "has_suspicious_content", False)
        has_susp = bool(raw_has_susp) if isinstance(raw_has_susp, bool) else False
        raw_susp = getattr(context_bundle, "suspicious_chunk_ids", [])
        susp_ids = list(raw_susp) if isinstance(raw_susp, (list, tuple, set)) else []
        raw_risk = getattr(context_bundle, "risk_patterns_detected", [])
        risk_pats = list(raw_risk) if isinstance(raw_risk, (list, tuple, set)) else []
        raw_def = getattr(context_bundle, "defense_action", "none")
        def_act = str(raw_def) if isinstance(raw_def, str) else "none"

        if (
            hasattr(session, "_cache_manager")
            and session._cache_manager
            and not session_id
            and not is_refusal
            and not has_susp
            and scorecard
            and scorecard.passed_quality_gate
            and scorecard.quality_state == "passed"
        ):
            try:
                eval_dict = (
                    scorecard.model_dump()
                    if hasattr(scorecard, "model_dump")
                    else scorecard.__dict__
                )
                final_bundle = {
                    "answer": clean_answer,
                    "citations": citations_data,
                    "is_refusal": is_refusal,
                    "evaluation": eval_dict,
                    "telemetry": {
                        "request_id": req_id,
                        "queue_wait_ms": queue_wait_ms,
                        "optimizer_latency_ms": lat7,
                        "retrieval_latency_ms": lat8,
                        "dense_latency_ms": dense_lat,
                        "sparse_latency_ms": sparse_lat,
                        "rerank_latency_ms": lat9,
                        "generation_latency_ms": lat10,
                        "eval_latency_ms": eval_lat,
                        "total_latency_ms": total_lat,
                        "channels_requested": channels_requested,
                        "channels_executed": channels_executed,
                        "channels_unavailable": channels_unavailable,
                        "retrieval_mode": retrieval_mode,
                        "retrieval_mode_before_fallback": retrieval_mode_before_fb,
                        "dense_candidate_count": dense_cnt,
                        "sparse_candidate_count": sparse_cnt,
                        "graph_candidate_count": graph_cnt,
                        "fused_candidate_count": len(candidates),
                        "retained_candidate_count": retained,
                        "initial_dense_candidate_count": init_dense_cnt,
                        "initial_sparse_candidate_count": init_sparse_cnt,
                        "initial_graph_candidate_count": init_graph_cnt,
                        "metadata_filtered_candidate_count": meta_filtered_cnt,
                        "fallback_dense_candidate_count": fb_dense_cnt,
                        "fallback_sparse_candidate_count": fb_sparse_cnt,
                        "fallback_graph_candidate_count": fb_graph_cnt,
                        "final_fused_candidate_count": len(candidates),
                        "final_admitted_candidate_count": retained,
                        "fallback_used": fb_used,
                        "fallback_reason": fb_reason,
                        "active_metadata_filters": active_filters,
                        "relaxed_metadata_filters": relaxed_filters,
                        "subquery_diagnostics": subquery_diag,
                        "valid_citation_count": len(citations),
                        "rejected_citation_count": grounding_res.rejected_citations_count,
                        "quality_state": scorecard.quality_state if scorecard else "unavailable",
                        "evaluator_available": scorecard.evaluator_available if scorecard else False,
                        "total_factual_claims": grounding_res.total_factual_claims,
                        "cited_factual_claims": grounding_res.cited_factual_claims,
                        "uncited_factual_claims": grounding_res.uncited_factual_claims,
                        "output_cleanliness_status": grounding_res.output_cleanliness_status,
                        "refusal_type": grounding_res.refusal_type,
                        "injection_detected": has_susp,
                        "suspicious_chunk_ids": susp_ids,
                        "risk_patterns_detected": risk_pats,
                        "defense_action_taken": def_act,
                        "answer_restricted": is_refusal,
                    },
                }
                await asyncio.to_thread(
                    session._cache_manager.store,
                    query=query,
                    tenant_id=tenant_id,
                    response_bundle=final_bundle,
                )
            except Exception as e:
                logger.warning(f"[{req_id}] Failed to cache stream response: {e}")

        # Persist turn to session store if session is active and not cancelled/timed out
        new_version = active_session_data.version if active_session_data else None
        turn_idx = active_session_data.turn_count if active_session_data else None
        if session_id and active_session_data and store and not cancelled and not timed_out:
            try:
                updated_sess = await asyncio.to_thread(
                    store.append_turn,
                    session_id=session_id,
                    tenant_id=tenant_id,
                    principal_id=active_principal,
                    expected_version=active_session_data.version,
                    user_query=query,
                    assistant_answer=clean_answer,
                    citations=citations_data,
                    current_corpus_version=active_corpus_ver,
                )
                new_version = updated_sess.version
                turn_idx = updated_sess.turn_count
            except ConcurrentSessionConflictError:
                logger.warning(f"[{req_id}] Concurrent modification on session '{session_id}'.")
                yield sse("error", {"status": "conflict", "error": "Concurrent modification conflict on session. Please retry.", "request_id": req_id})
                return
            except Exception as e:
                logger.warning(f"[{req_id}] Failed to append turn to session store: {e}")

        # Build honest evaluation output (NEVER fabricate passed_quality_gate=True)
        if scorecard:
            eval_payload = (
                scorecard.model_dump()
                if hasattr(scorecard, "model_dump")
                else scorecard.__dict__
            )
        else:
            eval_payload = {
                "faithfulness_score": None,
                "answer_relevance_score": None,
                "context_relevance_score": None,
                "passed_quality_gate": False,
                "quality_state": "unavailable",
                "evaluator_available": False,
                "failure_reasons": ["Evaluator was unavailable during stream."],
                "reasoning": "Evaluation unavailable.",
            }

        yield sse("done", {
            "status": "complete",
            "answer": clean_answer,
            "citations": citations_data,
            "retrieved_chunks": retrieved_chunks_provenance,
            "grounding": (
                grounding_res.model_dump()
                if hasattr(grounding_res, "model_dump")
                else grounding_res.__dict__
            ),
            "is_refusal": is_refusal,
            "response_class": "valid_refusal" if is_refusal else "grounded_answer",
            "evaluation": eval_payload,
            "session_id": session_id,
            "turn_index": turn_idx,
            "session_stale": session_stale,
            "telemetry": {
                "request_id": req_id,
                "queue_wait_ms": queue_wait_ms,
                "optimizer_latency_ms": lat7,
                "retrieval_latency_ms": lat8,
                "dense_latency_ms": dense_lat,
                "sparse_latency_ms": sparse_lat,
                "graph_latency_ms": 0.0,
                "rerank_latency_ms": lat9,
                "reranker_status": reranker_status,
                "reranker_fallback_used": reranker_fallback_used,
                "reranker_fallback_reason": reranker_fallback_reason,
                "generation_latency_ms": lat10,
                "eval_latency_ms": eval_lat,
                "total_latency_ms": total_lat,
                "channels_requested": channels_requested,
                "channels_executed": channels_executed,
                "channels_unavailable": channels_unavailable,
                "retrieval_mode": retrieval_mode,
                "retrieval_mode_before_fallback": retrieval_mode_before_fb,
                "dense_candidate_count": dense_cnt,
                "sparse_candidate_count": sparse_cnt,
                "graph_candidate_count": graph_cnt,
                "fused_candidate_count": len(candidates),
                "retained_candidate_count": retained,
                "initial_dense_candidate_count": init_dense_cnt,
                "initial_sparse_candidate_count": init_sparse_cnt,
                "initial_graph_candidate_count": init_graph_cnt,
                "metadata_filtered_candidate_count": meta_filtered_cnt,
                "fallback_dense_candidate_count": fb_dense_cnt,
                "fallback_sparse_candidate_count": fb_sparse_cnt,
                "fallback_graph_candidate_count": fb_graph_cnt,
                "final_fused_candidate_count": len(candidates),
                "final_admitted_candidate_count": retained,
                "fallback_used": fb_used,
                "fallback_reason": fb_reason,
                "active_metadata_filters": active_filters,
                "relaxed_metadata_filters": relaxed_filters,
                "subquery_diagnostics": subquery_diag,
                "context_tokens_used": tokens,
                "estimated_output_tokens": int(len(clean_answer.split()) * 1.3),
                "is_degraded": is_degraded,
                "degraded_reason": degraded_reason,
                "timed_out": timed_out,
                "cancelled": cancelled,
                "valid_citation_count": len(citations),
                "rejected_citation_count": grounding_res.rejected_citations_count,
                "quality_state": eval_payload.get("quality_state", "unavailable"),
                "evaluator_available": eval_payload.get("evaluator_available", False),
                "total_factual_claims": grounding_res.total_factual_claims,
                "cited_factual_claims": grounding_res.cited_factual_claims,
                "uncited_factual_claims": grounding_res.uncited_factual_claims,
                "output_cleanliness_status": grounding_res.output_cleanliness_status,
                "refusal_type": grounding_res.refusal_type,
                "injection_detected": has_susp,
                "suspicious_chunk_ids": susp_ids,
                "risk_patterns_detected": risk_pats,
                "defense_action_taken": def_act,
                "answer_restricted": is_refusal,
                "session_id": session_id,
                "is_multiturn": bool(session_id),
                "turn_index": turn_idx,
                "history_turns_used": len(session.chat_history),
                "session_stale": session_stale,
                "session_version": new_version,
            },
            "total_latency_ms": total_lat,
            "answer_length": len(clean_answer),
            "request_id": req_id,
        })

    except Exception as err:
        logger.error(f"[{req_id}] Unexpected error in async_phase10_pipeline_stream: {err}", exc_info=True)
        if tokens_emitted_count == 0:
            yield sse("error", {
                "status": "failed",
                "error_type": "pipeline_error",
                "error": "The service encountered an error processing your query. Please retry shortly.",
                "request_id": req_id,
                "tokens_emitted": 0,
                "fallback_available": True,
            })
        else:
            yield sse("error", {
                "status": "degraded_stream_interrupted",
                "error_type": "pipeline_error",
                "error": "Streaming response was interrupted due to an unexpected error.",
                "request_id": req_id,
                "tokens_emitted": tokens_emitted_count,
                "partial": True,
            })


# -----------------------------------------------------------------------------
# REQUEST SCHEMAS & API ENDPOINTS
# -----------------------------------------------------------------------------
class QueryRequest(BaseModel):
    query: str
    tenant_id: Optional[str] = None
    session_id: Optional[str] = None
    timeout_s: Optional[float] = None


class CreateSessionRequest(BaseModel):
    tenant_id: Optional[str] = None
    ttl_seconds: Optional[float] = None


@app.post("/api/phase10/sessions")
async def create_session_endpoint(
    payload: Optional[CreateSessionRequest] = None,
    user: AuthenticatedUser = Depends(get_current_user),
):
    """
    Creates a new conversational session bound to authenticated tenant and principal.
    Records tenant corpus version snapshot for drift/staleness detection.
    """
    requested_tenant = payload.tenant_id if payload else None
    resolved_tenant = enforce_tenant_scope(user, requested_tenant)
    principal_id = user.principal_id
    ttl = payload.ttl_seconds if payload else None

    # Fetch active corpus version
    ctrl = get_controller()
    sess = ctrl.create_session(tenant_id=resolved_tenant)
    active_corpus = "initial"
    if hasattr(sess, "_cache_manager") and sess._cache_manager:
        try:
            val = sess._cache_manager.get_tenant_corpus_version(resolved_tenant)
            if isinstance(val, str) and val.strip():
                active_corpus = val.strip()
        except Exception:
            pass

    store = get_session_store()
    session_data = await asyncio.to_thread(
        store.create_session,
        tenant_id=resolved_tenant,
        principal_id=principal_id,
        corpus_version=active_corpus,
        ttl_seconds=ttl,
    )

    return {
        "status": "created",
        "session_id": session_data.session_id,
        "tenant_id": session_data.tenant_id,
        "corpus_version": session_data.corpus_version,
        "created_at": session_data.created_at,
        "expires_at": session_data.expires_at,
        "ttl_seconds": session_data.expires_at - session_data.created_at,
    }


@app.get("/api/phase10/sessions/{session_id}")
async def get_session_endpoint(
    session_id: str,
    tenant_id: Optional[str] = Query(None),
    user: AuthenticatedUser = Depends(get_current_user),
):
    """Retrieves safe metadata for an active conversation session (no raw secret leakage)."""
    resolved_tenant = enforce_tenant_scope(user, tenant_id)
    store = get_session_store()
    try:
        session_data = await asyncio.to_thread(
            store.get_session,
            session_id=session_id,
            tenant_id=resolved_tenant,
            principal_id=user.principal_id,
        )
    except SessionOwnershipError:
        raise HTTPException(status_code=403, detail="Forbidden: You do not own this session.")
    except SessionExpiredError:
        raise HTTPException(status_code=410, detail="Session expired.")

    if not session_data:
        raise HTTPException(status_code=404, detail="Session not found.")

    return {
        "session_id": session_data.session_id,
        "tenant_id": session_data.tenant_id,
        "version": session_data.version,
        "corpus_version": session_data.corpus_version,
        "turn_count": session_data.turn_count,
        "total_tokens": session_data.total_tokens,
        "is_stale": session_data.is_stale,
        "created_at": session_data.created_at,
        "updated_at": session_data.updated_at,
        "expires_at": session_data.expires_at,
        "ttl_remaining_s": max(0.0, session_data.expires_at - time.time()),
    }


@app.delete("/api/phase10/sessions/{session_id}")
async def delete_session_endpoint(
    session_id: str,
    tenant_id: Optional[str] = Query(None),
    user: AuthenticatedUser = Depends(get_current_user),
):
    """Explicitly deletes and expires an active conversation session."""
    resolved_tenant = enforce_tenant_scope(user, tenant_id)
    store = get_session_store()
    try:
        deleted = await asyncio.to_thread(
            store.delete_session,
            session_id=session_id,
            tenant_id=resolved_tenant,
            principal_id=user.principal_id,
        )
    except SessionOwnershipError:
        raise HTTPException(status_code=403, detail="Forbidden: You do not own this session.")

    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found.")

    return {"status": "deleted", "session_id": session_id}


@app.post("/api/phase10/query")
async def query_phase10_post(
    request: Request,
    payload: QueryRequest,
    user: AuthenticatedUser = Depends(get_current_user),
):
    """
    Synchronous/JSON endpoint: Executes Phase 7-10 and returns complete RAGResponseBundle.
    Supports multi-turn sessions with optimistic locking, tenant rate limiting, and bounded concurrency.
    Enforces total request deadline and returns structured honest timeout responses instead of HTTP 500.
    """
    global _ACTIVE_REQUESTS, _WAITING_REQUESTS
    t_req_start = time.perf_counter()
    req_id = f"req_{int(time.time() * 1000)}_{os.urandom(4).hex()}"

    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    budget = _DEFAULT_BUDGET
    total_deadline_s = (
        float(payload.timeout_s)
        if (payload.timeout_s is not None and payload.timeout_s > 0)
        else getattr(budget, "total_request_timeout_s", 30.0)
    )

    if len(payload.query.strip()) > budget.max_query_length:
        raise HTTPException(
            status_code=400,
            detail=f"Query exceeds maximum allowed length of {budget.max_query_length} characters.",
        )

    if _WAITING_REQUESTS >= budget.max_queued_requests:
        raise HTTPException(
            status_code=503,
            detail="Server busy: Maximum request queue depth exceeded. Please retry shortly.",
        )

    resolved_tenant = enforce_tenant_scope(user, payload.tenant_id)

    guard = RequestResourceGuard(_REQUEST_SEMAPHORE, req_id)

    try:
        # Enforce per-tenant concurrency & rate limiting
        await get_rate_limiter().check_and_record(request, resolved_tenant, user=user)

        # Acquire cluster execution capacity within remaining budget
        elapsed = time.perf_counter() - t_req_start
        wait_timeout = max(0.1, total_deadline_s - elapsed)

        guard.enter_waiting()
        try:
            await asyncio.wait_for(_REQUEST_SEMAPHORE.acquire(), timeout=wait_timeout)
            guard.mark_semaphore_acquired()
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=503,
                detail="Server busy: Request timed out waiting in execution queue (queue_timeout).",
            )
        finally:
            guard.exit_waiting()

        guard.enter_active()

        store = get_session_store()
        controller = get_controller()
        sess = controller.create_session(
            tenant_id=resolved_tenant,
            session_id=payload.session_id,
            principal_id=user.principal_id,
            session_store=store,
        )

        # Apply remaining total deadline to pipeline chat execution
        elapsed = time.perf_counter() - t_req_start
        exec_timeout = max(0.1, total_deadline_s - elapsed)

        try:
            bundle = await asyncio.wait_for(
                asyncio.to_thread(
                    sess.chat,
                    message=payload.query.strip(),
                    tenant_id=resolved_tenant,
                    principal_id=user.principal_id,
                ),
                timeout=exec_timeout,
            )
            # Propagate request_id to telemetry
            if hasattr(bundle, "telemetry") and bundle.telemetry:
                bundle.telemetry.request_id = req_id
            return bundle.model_dump()

        except asyncio.TimeoutError:
            elapsed_ms = round((time.perf_counter() - t_req_start) * 1000.0, 2)
            logger.warning(f"[{req_id}] Total request execution deadline ({total_deadline_s}s) exceeded for query.")
            try:
                from online.phase10.generator import STANDARD_REFUSAL_MESSAGE
                from online.phase10.schemas import PipelineTelemetry, RAGResponseBundle, RAGTriadScorecard
            except ImportError:
                from generator import STANDARD_REFUSAL_MESSAGE
                from schemas import PipelineTelemetry, RAGResponseBundle, RAGTriadScorecard

            timeout_telem = PipelineTelemetry(
                request_id=req_id,
                total_latency_ms=elapsed_ms,
                is_degraded=True,
                degraded_reason="total_request_deadline_exceeded",
                timed_out=True,
                response_class="timeout",
            )
            timeout_bundle = RAGResponseBundle(
                answer=STANDARD_REFUSAL_MESSAGE,
                citations=[],
                is_refusal=True,
                response_class="timeout",
                evaluation=RAGTriadScorecard(
                    passed_quality_gate=False,
                    quality_state="unavailable",
                    evaluator_available=False,
                    failure_reasons=["Total request execution budget exceeded."],
                    reasoning="Query execution exceeded total request deadline.",
                ),
                telemetry=timeout_telem,
            )
            return JSONResponse(
                status_code=504,
                content=timeout_bundle.model_dump(),
                headers={"X-Request-ID": req_id},
            )

    except HTTPException:
        raise
    except SessionOwnershipError:
        raise HTTPException(status_code=403, detail="Forbidden: You do not own this session.")
    except SessionExpiredError:
        raise HTTPException(status_code=410, detail="Session has expired.")
    except SessionNotFoundError:
        raise HTTPException(status_code=404, detail="Session not found.")
    except ConcurrentSessionConflictError:
        raise HTTPException(status_code=409, detail="Concurrent session modification conflict. Please retry.")
    except Exception as ex:
        logger.error(f"[{req_id}] Unexpected error in query endpoint: {ex}", exc_info=True)
        raise HTTPException(
            status_code=503,
            detail=f"Service temporarily unavailable [{req_id}]: Please retry shortly.",
        )
    finally:
        guard.release_all()


@app.post("/api/phase10/stream")
async def stream_phase10_post(
    payload: QueryRequest,
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
):
    """
    POST endpoint: Streams Phase 10 generation asynchronously via SSE.
    Guarantees bounded concurrency, queue depth limits, per-tenant rate limits, and session isolation.
    """
    global _ACTIVE_REQUESTS, _WAITING_REQUESTS
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    budget = _DEFAULT_BUDGET
    if payload.timeout_s is not None and float(payload.timeout_s) > 0:
        import dataclasses
        budget = dataclasses.replace(
            _DEFAULT_BUDGET,
            total_request_timeout_s=float(payload.timeout_s),
            max_stream_duration_s=float(payload.timeout_s),
        )
    if len(payload.query.strip()) > budget.max_query_length:
        raise HTTPException(
            status_code=400,
            detail=f"Query exceeds maximum allowed length of {budget.max_query_length} characters.",
        )

    if _WAITING_REQUESTS >= budget.max_queued_requests:
        raise HTTPException(
            status_code=503,
            detail="Server busy: Maximum request queue depth exceeded. Please retry shortly.",
        )

    resolved_tenant = enforce_tenant_scope(user, payload.tenant_id)

    # Enforce per-tenant concurrency & rate limiting
    await get_rate_limiter().check_and_record(request, resolved_tenant, user=user)

    # Validate session if requested
    session_data = None
    if payload.session_id:
        store = get_session_store()
        try:
            session_data = await asyncio.to_thread(
                store.get_session,
                session_id=payload.session_id,
                tenant_id=resolved_tenant,
                principal_id=user.principal_id,
            )
            if not session_data:
                raise HTTPException(status_code=404, detail=f"Session '{payload.session_id}' not found.")
        except SessionOwnershipError:
            raise HTTPException(status_code=403, detail="Forbidden: You do not own this session.")
        except SessionExpiredError:
            raise HTTPException(status_code=410, detail="Session has expired.")

    req_id = f"req_{int(time.time() * 1000)}_{os.urandom(4).hex()}"

    guard = RequestResourceGuard(_REQUEST_SEMAPHORE, req_id)
    t_wait_start = time.perf_counter()
    guard.enter_waiting()
    try:
        await asyncio.wait_for(_REQUEST_SEMAPHORE.acquire(), timeout=budget.total_request_timeout_s)
        guard.mark_semaphore_acquired()
    except asyncio.TimeoutError:
        guard.release_all()
        raise HTTPException(
            status_code=503,
            detail="Server busy: Request timed out waiting in execution queue (queue_timeout).",
        )
    finally:
        guard.exit_waiting()

    guard.enter_active()
    queue_wait_ms = round((time.perf_counter() - t_wait_start) * 1000.0, 2)

    async def stream_wrapper():
        tokens_emitted_count = 0
        try:
            async for event in async_phase10_pipeline_stream(
                query=payload.query.strip(),
                tenant_id=resolved_tenant,
                request=request,
                budget=budget,
                request_id=req_id,
                queue_wait_ms=queue_wait_ms,
                session_id=payload.session_id,
                principal_id=user.principal_id,
                session_data=session_data,
            ):
                if "event: token" in event:
                    tokens_emitted_count += 1
                yield event
        except asyncio.CancelledError:
            logger.info(f"[{req_id}] Client disconnected during streaming. Aborting.")
            raise
        except asyncio.TimeoutError:
            if tokens_emitted_count == 0:
                yield format_sse_event("error", {
                    "status": "timeout",
                    "error_type": "total_request_timeout",
                    "error": f"Gateway Timeout: Request execution exceeded budget ({budget.total_request_timeout_s}s).",
                    "request_id": req_id,
                    "tokens_emitted": 0,
                    "fallback_available": True,
                })
            else:
                yield format_sse_event("error", {
                    "status": "degraded_stream_interrupted",
                    "error_type": "total_request_timeout",
                    "error": "Streaming response was interrupted due to execution timeout.",
                    "request_id": req_id,
                    "tokens_emitted": tokens_emitted_count,
                    "partial": True,
                })
        except Exception as ex:
            logger.error(f"[{req_id}] Stream wrapper caught error: {ex}", exc_info=True)
            if tokens_emitted_count == 0:
                yield format_sse_event("error", {
                    "status": "failed",
                    "error_type": "pipeline_error",
                    "error": "The service encountered an error processing your query. Please retry shortly.",
                    "request_id": req_id,
                    "tokens_emitted": 0,
                    "fallback_available": True,
                })
            else:
                yield format_sse_event("error", {
                    "status": "degraded_stream_interrupted",
                    "error_type": "pipeline_error",
                    "error": "Streaming response was interrupted due to an unexpected error.",
                    "request_id": req_id,
                    "tokens_emitted": tokens_emitted_count,
                    "partial": True,
                })
        finally:
            guard.release_all()

    return StreamingResponse(
        stream_wrapper(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Request-ID": req_id,
        },
    )


@app.get("/api/phase10/stream")
async def stream_phase10_get(
    request: Request,
    query: str = Query(..., description="User query message"),
    tenant_id: Optional[str] = Query(None, description="Optional tenant scope ID"),
    session_id: Optional[str] = Query(None, description="Optional active session ID"),
    user: AuthenticatedUser = Depends(get_current_user),
):
    """
    GET endpoint: Streams Phase 10 generation asynchronously via SSE.
    Guarantees bounded concurrency, queue depth limits, per-tenant rate limits, and session isolation.
    """
    global _ACTIVE_REQUESTS, _WAITING_REQUESTS
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    budget = _DEFAULT_BUDGET
    if len(query.strip()) > budget.max_query_length:
        raise HTTPException(
            status_code=400,
            detail=f"Query exceeds maximum allowed length of {budget.max_query_length} characters.",
        )

    if _WAITING_REQUESTS >= budget.max_queued_requests:
        raise HTTPException(
            status_code=503,
            detail="Server busy: Maximum request queue depth exceeded. Please retry shortly.",
        )

    resolved_tenant = enforce_tenant_scope(user, tenant_id)

    # Enforce per-tenant concurrency & rate limiting
    await get_rate_limiter().check_and_record(request, resolved_tenant, user=user)

    # Validate session if requested
    session_data = None
    if session_id:
        store = get_session_store()
        try:
            session_data = await asyncio.to_thread(
                store.get_session,
                session_id=session_id,
                tenant_id=resolved_tenant,
                principal_id=user.principal_id,
            )
            if not session_data:
                raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        except SessionOwnershipError:
            raise HTTPException(status_code=403, detail="Forbidden: You do not own this session.")
        except SessionExpiredError:
            raise HTTPException(status_code=410, detail="Session has expired.")

    req_id = f"req_{int(time.time() * 1000)}_{os.urandom(4).hex()}"

    guard = RequestResourceGuard(_REQUEST_SEMAPHORE, req_id)
    t_wait_start = time.perf_counter()
    guard.enter_waiting()
    try:
        await asyncio.wait_for(_REQUEST_SEMAPHORE.acquire(), timeout=budget.total_request_timeout_s)
        guard.mark_semaphore_acquired()
    except asyncio.TimeoutError:
        guard.release_all()
        raise HTTPException(
            status_code=503,
            detail="Server busy: Request timed out waiting in execution queue (queue_timeout).",
        )
    finally:
        guard.exit_waiting()

    guard.enter_active()
    queue_wait_ms = round((time.perf_counter() - t_wait_start) * 1000.0, 2)

    async def stream_wrapper():
        tokens_emitted_count = 0
        try:
            async for event in async_phase10_pipeline_stream(
                query=query.strip(),
                tenant_id=resolved_tenant,
                request=request,
                budget=budget,
                request_id=req_id,
                queue_wait_ms=queue_wait_ms,
                session_id=session_id,
                principal_id=user.principal_id,
                session_data=session_data,
            ):
                if "event: token" in event:
                    tokens_emitted_count += 1
                yield event
        except asyncio.CancelledError:
            logger.info(f"[{req_id}] Client disconnected during streaming. Aborting.")
            raise
        except asyncio.TimeoutError:
            if tokens_emitted_count == 0:
                yield format_sse_event("error", {
                    "status": "timeout",
                    "error_type": "total_request_timeout",
                    "error": f"Gateway Timeout: Request execution exceeded budget ({budget.total_request_timeout_s}s).",
                    "request_id": req_id,
                    "tokens_emitted": 0,
                    "fallback_available": True,
                })
            else:
                yield format_sse_event("error", {
                    "status": "degraded_stream_interrupted",
                    "error_type": "total_request_timeout",
                    "error": "Streaming response was interrupted due to execution timeout.",
                    "request_id": req_id,
                    "tokens_emitted": tokens_emitted_count,
                    "partial": True,
                })
        except Exception as ex:
            logger.error(f"[{req_id}] Stream wrapper caught error: {ex}", exc_info=True)
            if tokens_emitted_count == 0:
                yield format_sse_event("error", {
                    "status": "failed",
                    "error_type": "pipeline_error",
                    "error": "The service encountered an error processing your query. Please retry shortly.",
                    "request_id": req_id,
                    "tokens_emitted": 0,
                    "fallback_available": True,
                })
            else:
                yield format_sse_event("error", {
                    "status": "degraded_stream_interrupted",
                    "error_type": "pipeline_error",
                    "error": "Streaming response was interrupted due to an unexpected error.",
                    "request_id": req_id,
                    "tokens_emitted": tokens_emitted_count,
                    "partial": True,
                })
        finally:
            guard.release_all()

    return StreamingResponse(
        stream_wrapper(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Request-ID": req_id,
        },
    )


@app.get("/api/phase10/diagnostics", tags=["Operations"])
async def diagnostics_endpoint(user: AuthenticatedUser = Depends(require_tenant_admin)) -> JSONResponse:
    """
    Exposes safe operational metrics, queue depth, and per-tenant rate limit counters.
    If caller is tenant admin, returns metrics scoped strictly to their own tenant.
    If caller is platform admin, returns global cluster metrics.
    All secrets, passwords, connection strings, and API keys are strictly redacted.
    """
    db_stats: Any = "unreachable"
    try:
        import online.db.pool as db_pool_mod
        pool = await db_pool_mod.get_db_pool()
        if user.is_platform_admin:
            db_stats = {
                "size": pool.get_size(),
                "idle": pool.get_idle_size(),
                "status": "connected",
            }
        else:
            db_stats = {"status": "connected"}
    except Exception as e:
        db_stats = {"status": "error", "error": str(e)}

    
    try:
        tenant_stats = {user.tenant_id: await get_rate_limiter().get_status(user.tenant_id)}
    except:
        tenant_stats = {"status": "managed_by_redis"}
    return JSONResponse(
        content={
            "status": "ok",
            "active_requests": _ACTIVE_REQUESTS,
            "waiting_requests": _WAITING_REQUESTS,
            "database": db_stats,
            "tenant_rate_limits": tenant_stats,
        }
    )


# -----------------------------------------------------------------------------
# LAUNCHER CLI
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PHASE10_API_PORT", "8001"))
    print(f"\n[LAUNCHING] Phase 10 Standalone Grounded Async API on http://127.0.0.1:{port} ...")
    uvicorn.run("api:app", host="127.0.0.1", port=port, reload=False)


class CacheInvalidatePayload(BaseModel):
    tenant_id: Optional[str] = None


@app.post("/api/cache/invalidate")
async def invalidate_cache(
    request: Request,
    tenant_id: Optional[str] = Query(None),
    payload: Optional[CacheInvalidatePayload] = None,
    user: AuthenticatedUser = Depends(get_current_user),
):
    """
    Invalidates semantic query cache.
    Tenant callers can only invalidate their own tenant cache (requires CORPUS_MANAGE).
    Global invalidation ('*') strictly requires PLATFORM_ADMIN.
    """
    target_tenant = tenant_id or (payload.tenant_id if payload else None)
    if not target_tenant:
        try:
            body = await request.json()
            target_tenant = body.get("tenant_id")
        except Exception:
            pass

    if not target_tenant:
        target_tenant = user.tenant_id

    # Only TenantAdmin, CorpusManager, or PlatformAdmin can invalidate
    if not user.has_permission(Permission.CORPUS_MANAGE):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Administrative privileges required to invalidate cache."
        )

    if target_tenant == "*":
        if not user.has_permission(Permission.PLATFORM_ADMIN):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Forbidden: Platform Admin privileges required for global cache invalidation."
            )
        resolved_tenant = "*"
    else:
        resolved_tenant = enforce_tenant_scope(user, target_tenant, request=request)

    ctrl = get_controller()
    sess = ctrl.create_session(
        tenant_id=resolved_tenant if resolved_tenant != "*" else "system",
        user_id=user.principal_id,
    )
    if hasattr(sess, "_cache_manager") and sess._cache_manager:
        if resolved_tenant == "*":
            sess._cache_manager.invalidate_all()
        else:
            sess._cache_manager.invalidate_tenant(resolved_tenant)

    return {"status": "success", "message": f"Cache invalidated for '{resolved_tenant}'."}


@app.get("/api/cache/stats")
async def get_cache_stats(
    user: AuthenticatedUser = Depends(require_admin),
):
    """Retrieves cluster-wide semantic cache statistics. Requires platform_admin."""
    ctrl = get_controller()
    sess = ctrl.create_session(tenant_id="system", user_id=user.principal_id)
    stats = {}
    if hasattr(sess, "_cache_manager") and sess._cache_manager:
        stats = sess._cache_manager.get_stats()
    return {"status": "success", "stats": stats}


@app.post("/api/phase10/feedback", status_code=201)
async def submit_feedback(
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
):
    """Submits user feedback securely bound to the authenticated tenant."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    
    requested_tenant = body.get("tenant_id")
    resolved_tenant = enforce_tenant_scope(user, requested_tenant, request=request)
        
    store = get_feedback_store()
    if store is not None and FeedbackSubmissionRequest is not None:
        try:
            req_model = FeedbackSubmissionRequest(**body)
            kwargs = req_model.model_dump()
            kwargs["tenant_id"] = resolved_tenant
            kwargs["principal_id"] = user.principal_id
            from online.feedback.schemas import sanitize_text
            if kwargs.get("issue_description"): kwargs["issue_description"] = sanitize_text(kwargs["issue_description"])
            kwargs["query_sanitized"] = sanitize_text(kwargs.get("user_query")) if kwargs.get("user_query") else "unknown"
            kwargs["answer_snippet"] = sanitize_text(kwargs.get("answer_text")) if kwargs.get("answer_text") else "unknown"
            if kwargs.get("pipeline_version") is None: kwargs["pipeline_version"] = "v1"
            if kwargs.get("model_version") is None: kwargs["model_version"] = "gemini-3.6-flash"
            if kwargs.get("prompt_version") is None: kwargs["prompt_version"] = "v1"
            record = FeedbackRecord(**kwargs)
            res = store.save_feedback(record)
            return {"status": "created", "feedback_id": res.feedback_id}
        except Exception as e:
            logger.error("Feedback submission error: %s", e)
            raise HTTPException(status_code=422, detail="Invalid feedback payload structure.")

    return {"status": "success", "feedback_id": "dummy"}


from fastapi import Query
from online.feedback.schemas import ReviewSubmissionRequest, ReviewRecord
from evaluation.promotion_gate import PromotionGate
from evaluation.schemas import EvaluationReport


@app.get("/api/phase10/feedback/{fb_id}")
async def get_feedback(
    fb_id: str,
    tenant_id: str = Query(...),
    user: AuthenticatedUser = Depends(get_current_user),
):
    """Retrieves specific feedback record strictly scoped to caller's tenant."""
    resolved_tenant = enforce_tenant_scope(user, tenant_id)
    store = get_feedback_store()
    if store is None:
        raise HTTPException(status_code=503, detail="Feedback store unavailable.")
    fb = store.get_feedback(resolved_tenant, fb_id)
    if not fb:
        raise HTTPException(status_code=404, detail="Feedback not found.")
    return {"status": "success", "feedback": fb.model_dump()}


@app.post("/api/phase10/feedback/{fb_id}/review")
async def review_feedback(
    fb_id: str,
    request: Request,
    tenant_id: str = Query(...),
    user: AuthenticatedUser = Depends(require_permission(Permission.CORPUS_MANAGE)),
):
    """Reviews user feedback. Requires CORPUS_MANAGE permission."""
    resolved_tenant = enforce_tenant_scope(user, tenant_id)
    try:
        body = await request.json()
    except Exception:
        body = {}
    
    store = get_feedback_store()
    if store is None:
        raise HTTPException(status_code=503, detail="Feedback store unavailable.")
        
    fb = store.get_feedback(resolved_tenant, fb_id)
    if not fb:
        raise HTTPException(status_code=404, detail="Feedback not found.")
        
    try:
        req_model = ReviewSubmissionRequest(**body)
        reviewer = user.principal_id
        
        review = store.get_review_by_feedback(resolved_tenant, fb_id)
        if not review:
            from online.feedback.schemas import ReviewStatus
            review = ReviewRecord(
                feedback_id=fb_id,
                tenant_id=resolved_tenant,
                reviewer_id=reviewer,
                status=ReviewStatus.NEW
            )
            
        if review.status == ReviewStatus.NEW and req_model.status == ReviewStatus.ACCEPTED_AS_EVAL_CASE:
            review.transition_to(ReviewStatus.TRIAGED, reviewer_id=reviewer, note="Auto-triaged")
            
        review.transition_to(
            new_status=req_model.status,
            reviewer_id=reviewer,
            note=req_model.review_notes,
        )
        if req_model.expected_answer_notes:
            review.expected_answer_notes = req_model.expected_answer_notes
        if req_model.expected_doc_ids:
            review.expected_doc_ids = req_model.expected_doc_ids
        if req_model.target_query_category:
            review.target_query_category = req_model.target_query_category
            
        res = store.save_review(review)
        return {"status": "success", "review": res.model_dump()}
    except Exception as e:
        logger.error("Review schema validation failed: %s", e)
        raise HTTPException(status_code=422, detail="Invalid review payload.")


@app.post("/api/phase10/feedback/export-eval")
async def export_eval_cases(
    tenant_id: str = Query(...),
    user: AuthenticatedUser = Depends(require_permission(Permission.CORPUS_MANAGE)),
):
    """Exports accepted evaluation cases for regression test suites. Requires CORPUS_MANAGE."""
    resolved_tenant = enforce_tenant_scope(user, tenant_id)
    store = get_feedback_store()
    if store is None:
        raise HTTPException(status_code=503, detail="Feedback store unavailable.")
    
    cases = store.export_accepted_evaluation_cases(resolved_tenant)
    return {"status": "success", "count": len(cases), "cases": cases}


@app.post("/api/phase10/promotion/evaluate")
async def evaluate_promotion(
    request: Request,
    user: AuthenticatedUser = Depends(require_admin),
):
    """Evaluates candidate release against baseline promotion gates. Requires platform_admin."""
    try:
        body = await request.json()
    except Exception:
        body = {}
        
    requested_tenant = body.get("tenant_id")
    resolved_tenant = enforce_tenant_scope(user, requested_tenant)
        
    try:
        base_rep = EvaluationReport(**body.get("baseline_report", {}))
        cand_rep = EvaluationReport(**body.get("candidate_report", {}))
        newly_rev = body.get("newly_reviewed_cases_count", 0)
        gate = PromotionGate()
        decision = gate.evaluate_candidate(candidate_report=cand_rep, baseline_report=base_rep, newly_reviewed_cases_count=newly_rev)
        return {"status": "success", "decision": decision.decision.value, "details": decision.model_dump(), "tenant_id": resolved_tenant}
    except Exception as e:
        logger.error("Promotion gate evaluation failed: %s", e)
        raise HTTPException(status_code=422, detail="Invalid evaluation report payload.")

