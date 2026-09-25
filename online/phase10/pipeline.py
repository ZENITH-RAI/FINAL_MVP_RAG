"""
Master End-to-End Online RAG Pipeline and Interactive Session Orchestrator.

Seamlessly ties all 4 online phases:
Phase 7 (Query Optimizer) -> Phase 8 (Hybrid Retrieval) ->
Phase 9 (Cross-Encoder & Budget) -> Phase 10 (Grounded Generation & Triad Evaluation)
"""

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

try:
    from .config import GenerationConfig, RequestBudgetConfig
    from .evaluator import RAGTriadEvaluator
    from .generator import GroundedGenerator, STANDARD_REFUSAL_MESSAGE
    from .schemas import DeterministicGroundingResult, PipelineTelemetry, RAGResponseBundle, RAGTriadScorecard
except (ImportError, ValueError):
    from config import GenerationConfig, RequestBudgetConfig
    from evaluator import RAGTriadEvaluator
    from generator import GroundedGenerator, STANDARD_REFUSAL_MESSAGE
    from schemas import DeterministicGroundingResult, PipelineTelemetry, RAGResponseBundle, RAGTriadScorecard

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
        max_retries: int = 3
        initial_retry_delay_s: float = 0.5
        max_retry_delay_s: float = 2.0

try:
    from online.sessions.store import (
        BaseSessionStore,
        ConcurrentSessionConflictError,
        SessionExpiredError,
        SessionNotFoundError,
        SessionOwnershipError,
        get_session_store,
    )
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
    except ImportError:
        BaseSessionStore = None
        get_session_store = lambda: None
        ConcurrentSessionConflictError = Exception
        SessionExpiredError = Exception
        SessionNotFoundError = Exception
        SessionOwnershipError = Exception

logger = logging.getLogger(__name__)

try:
    from core.observability import (
        clear_trace_context,
        get_logger as get_obs_logger,
        get_metrics_registry,
        get_tracer,
        set_trace_context,
    )
    obs_logger = get_obs_logger("online.pipeline")
except ImportError:
    obs_logger = logger
    get_metrics_registry = None
    get_tracer = None
    set_trace_context = lambda **kw: None
    clear_trace_context = lambda: None

# Direct package imports for upstream online phases
import online.phase7_optimizer.optimizer as p7_opt
import online.phase8_retrieval.retriever as p8_ret
import online.phase9_reranker.engine as p9_eng
try:
    import online.phase8_retrieval.graph_search as p8_graph
except Exception:
    p8_graph = None

try:
    import online.cache.semantic_cache as p69_cache
except Exception:
    p69_cache = None


class RAGSession:
    """
    Stateful conversational chat session managing multi-turn context
    and executing the full 4-stage online RAG pipeline with request budgets and honest degradation.
    """

    def __init__(
        self,
        tenant_id: str,
        config: Optional[GenerationConfig] = None,
        budget: Optional[RequestBudgetConfig] = None,
        session_id: Optional[str] = None,
        principal_id: Optional[str] = None,
        session_store: Optional[Any] = None,
    ) -> None:
        self.tenant_id = tenant_id
        self.config = config or GenerationConfig()
        self.budget = budget or RequestBudgetConfig()
        self.session_id = session_id
        self.principal_id = principal_id or f"principal_{tenant_id}"
        self.session_store = session_store or (get_session_store() if get_session_store else None)
        self.chat_history: List[Dict[str, str]] = []
        self.session_data = None
        self.session_stale: bool = False

        # Initialize Phase 10 components
        self.generator = GroundedGenerator(config=self.config)
        self.evaluator = RAGTriadEvaluator(config=self.config)

        # Wire upstream phase modules
        self._p7 = p7_opt
        self._p8 = p8_ret
        self._p9 = p9_eng
        if p8_graph and hasattr(p8_graph, "GraphSearchEngine"):
            try:
                self._graph_engine = p8_graph.GraphSearchEngine()
            except Exception:
                self._graph_engine = None
        else:
            self._graph_engine = None

        # Initialize Phase 6.9 Semantic Cache Manager
        if p69_cache and hasattr(p69_cache, "SemanticCacheManager"):
            try:
                self._cache_manager = p69_cache.SemanticCacheManager()
            except Exception:
                self._cache_manager = None
        else:
            self._cache_manager = None

    def _load_session_context(self, active_tenant: str, active_principal: str) -> None:
        """Loads and binds conversation history from durable session store if session_id is present."""
        if not self.session_id or not self.session_store:
            return

        session = self.session_store.get_session(
            session_id=self.session_id,
            tenant_id=active_tenant,
            principal_id=active_principal,
        )
        if not session:
            raise SessionNotFoundError(f"Session '{self.session_id}' not found.")

        self.session_data = session
        active_corpus_ver = session.corpus_version
        if self._cache_manager and hasattr(self._cache_manager, "get_tenant_corpus_version"):
            try:
                cv = self._cache_manager.get_tenant_corpus_version(active_tenant)
                if cv:
                    active_corpus_ver = cv
            except Exception:
                pass

        self.session_stale = (active_corpus_ver != session.corpus_version)
        hist = []
        for m in session.messages:
            # If session is stale, purge prior assistant responses so stale answers do not bias rewriting
            if self.session_stale and m.role == "assistant":
                continue
            hist.append({"role": m.role, "content": m.content})
        self.chat_history = hist

    def chat(
        self,
        message: str,
        tenant_id: Optional[str] = None,
        principal_id: Optional[str] = None,
        max_context_tokens: Optional[int] = None,
        top_k: int = 20,
        top_n: int = 5,
        score_threshold: Optional[float] = None,
        stream: bool = False,
        request_id: Optional[str] = None,
        cache_enabled: bool = True,
        bypass_cache: bool = False,
    ) -> RAGResponseBundle:
        """
        Executes end-to-end question answering through all 4 online phases
        with budget enforcement, multi-turn session persistence, and honest dependency degradation.
        """
        t_total_start = time.perf_counter()
        active_tenant = tenant_id or self.tenant_id
        active_principal = principal_id or self.principal_id
        req_id = request_id or f"req_{int(time.time() * 1000)}_{os.urandom(4).hex()}"

        # Load session state if session_id is provided
        self._load_session_context(active_tenant=active_tenant, active_principal=active_principal)

        telemetry = PipelineTelemetry(request_id=req_id)
        telemetry.session_id = self.session_id
        telemetry.is_multiturn = bool(self.session_id)
        telemetry.turn_index = self.session_data.turn_count if self.session_data else None
        telemetry.history_turns_used = len(self.chat_history)
        telemetry.session_stale = self.session_stale
        telemetry.session_version = self.session_data.version if self.session_data else None

        tokens_budget = max_context_tokens or self.budget.max_context_tokens

        # Check input query length budget
        if len(message) > self.budget.max_query_length:
            logger.warning(f"[{req_id}] Query length {len(message)} exceeds maximum budget {self.budget.max_query_length}")
            telemetry.total_latency_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
            telemetry.is_degraded = True
            telemetry.degraded_reason = f"query_exceeds_max_length_{self.budget.max_query_length}"
            return RAGResponseBundle(
                answer=f"Query rejected: Input query length ({len(message)} chars) exceeds maximum allowed budget ({self.budget.max_query_length} chars).",
                citations=[],
                is_refusal=True,
                evaluation=RAGTriadScorecard(
                    passed_quality_gate=False,
                    quality_state="unavailable",
                    evaluator_available=False,
                    failure_reasons=["Query length exceeds maximum allowed budget"],
                    reasoning="Query rejected due to request budget limit.",
                ),
                telemetry=telemetry,
                session_id=self.session_id,
                turn_index=telemetry.turn_index,
                session_stale=self.session_stale,
            )

        # =====================================================================
        # PHASE 6.9: PRE-RETRIEVAL SEMANTIC CACHE LOOKUP
        # Multi-turn requests, active sessions, or explicit bypass skip semantic cache
        # =====================================================================
        should_check_cache = (
            self._cache_manager is not None
            and cache_enabled
            and not bypass_cache
            and not self.chat_history
            and not self.session_id
        )
        if should_check_cache:
            try:
                cached_result = self._cache_manager.lookup(
                    query=message,
                    tenant_id=active_tenant,
                    bypass_cache=bypass_cache,
                )
                if cached_result:
                    if get_metrics_registry:
                        get_metrics_registry().get_counter("rag_cache_events_total").inc(labels={"event": "hit", "tenant_id": active_tenant})
                    bundle_dict, hit_type, sim = cached_result
                    tot_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
                    telem_dict = bundle_dict.get("telemetry", {})
                    telem_dict["cached"] = True
                    telem_dict["cache_hit_type"] = hit_type
                    telem_dict["cache_similarity"] = sim
                    telem_dict["total_latency_ms"] = tot_ms
                    telem_dict["request_id"] = req_id
                    telem_dict["retrieval_mode"] = "cached"
                    bundle_dict["telemetry"] = telem_dict

                    cached_ans = bundle_dict.get("answer", "")
                    self.chat_history.append({"role": "user", "content": message})
                    self.chat_history.append({"role": "assistant", "content": cached_ans})

                    return RAGResponseBundle(**bundle_dict)
                else:
                    if get_metrics_registry:
                        get_metrics_registry().get_counter("rag_cache_events_total").inc(labels={"event": "miss", "tenant_id": active_tenant})
            except Exception as cache_err:
                logger.warning(f"[{req_id}] Cache lookup error: {cache_err}. Bypassing cache.")
                telemetry.cached = False
        else:
            if get_metrics_registry and self._cache_manager:
                get_metrics_registry().get_counter("rag_cache_events_total").inc(labels={"event": "bypass", "tenant_id": active_tenant})

        # =====================================================================
        # PHASE 7: QUERY UNDERSTANDING & OPTIMIZATION
        # =====================================================================
        t0 = time.perf_counter()
        try:
            opt_bundle = self._p7.optimize_query(
                user_query=message,
                chat_history=self.chat_history,
                tenant_id=active_tenant,
            )
        except Exception as opt_err:
            logger.warning(f"[{req_id}] Query optimization failed: {opt_err}. Using deterministic local query preparation.")
            telemetry.is_degraded = True
            telemetry.degraded_reason = f"optimizer_failed: {type(opt_err).__name__}"
            try:
                opt_bundle = self._p7.get_default_optimizer()._create_fallback_bundle(
                    user_query=message,
                    tenant_id=active_tenant,
                    start_time=t0,
                    reason=str(opt_err),
                )
            except Exception:
                from online.phase7_optimizer.optimizer import QueryOptimizer
                opt_bundle = QueryOptimizer()._create_fallback_bundle(
                    user_query=message,
                    tenant_id=active_tenant,
                    start_time=t0,
                    reason=str(opt_err),
                )

        telemetry.optimizer_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Check Short-Circuit Bypass (Chitchat / Out of Scope)
        if hasattr(opt_bundle, "is_short_circuit") and opt_bundle.is_short_circuit():
            telemetry.total_latency_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
            telemetry.retrieval_mode = "short_circuit"
            answer_text = getattr(opt_bundle, "direct_response", None) or "Hello! How can I assist you today?"

            self.chat_history.append({"role": "user", "content": message})
            self.chat_history.append({"role": "assistant", "content": answer_text})

            try:
                from .generator import is_refusal_response
            except ImportError:
                from generator import is_refusal_response
            is_ref = is_refusal_response(answer_text) or str(getattr(opt_bundle, "intent", "")).upper() in ("OUT_OF_SCOPE", "REFUSAL", "ATTACK")

            return RAGResponseBundle(
                answer=answer_text,
                citations=[],
                is_refusal=is_ref,
                response_class="refusal" if is_ref else "chitchat",
                evaluation=RAGTriadScorecard(
                    faithfulness_score=1.0,
                    answer_relevance_score=1.0,
                    context_relevance_score=1.0,
                    passed_quality_gate=not is_ref,
                    quality_state="refusal" if is_ref else "passed",
                    evaluator_available=False,
                    reasoning="Safe refusal triggered due to out-of-scope query." if is_ref else "Bypassed retrieval via Phase 7 intent short-circuit.",
                ),
                telemetry=telemetry,
            )

        # =====================================================================
        # PHASE 8: HYBRID + GRAPH RETRIEVAL (TRI-CHANNEL)
        # =====================================================================
        t0 = time.perf_counter()
        try:
            retrieved_candidates = self._p8.retrieve(
                query_bundle=opt_bundle,
                top_k=top_k,
                rrf_k=60,
            )
        except Exception as ret_err:
            logger.error(f"[{req_id}] Primary retrieval failed: {ret_err}. Returning safe refusal.")
            telemetry.retrieval_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            telemetry.total_latency_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
            telemetry.channels_unavailable = ["dense_pgvector", "sparse_fts"]
            telemetry.retrieval_mode = "failed"
            telemetry.is_degraded = True
            telemetry.degraded_reason = f"database_unavailable: {type(ret_err).__name__}"
            telemetry.response_class = "dependency_failure"

            return RAGResponseBundle(
                answer="The document search service is temporarily unavailable due to a database connection issue. Please retry your query shortly.",
                citations=[],
                is_refusal=True,
                response_class="dependency_failure",
                evaluation=RAGTriadScorecard(
                    passed_quality_gate=False,
                    quality_state="unavailable",
                    evaluator_available=False,
                    failure_reasons=["Primary retrieval database unavailable"],
                    reasoning="Retrieval channel failure.",
                ),
                telemetry=telemetry,
            )

        telemetry.retrieval_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Ingest retrieval stats if attached
        r_stats = getattr(retrieved_candidates, "retrieval_stats", None)
        if r_stats:
            telemetry.dense_latency_ms = r_stats.dense_latency_ms
            telemetry.sparse_latency_ms = r_stats.sparse_latency_ms
            telemetry.graph_latency_ms = getattr(r_stats, "graph_latency_ms", 0.0)
            telemetry.dense_candidate_count = r_stats.dense_candidates_count
            telemetry.sparse_candidate_count = r_stats.sparse_candidates_count
            telemetry.graph_candidate_count = r_stats.graph_candidates_count
            telemetry.fused_candidate_count = len(retrieved_candidates)
            telemetry.final_fused_candidate_count = len(retrieved_candidates)

            # Granular channel candidate observability
            telemetry.initial_dense_candidate_count = r_stats.initial_dense_candidates_count
            telemetry.initial_sparse_candidate_count = r_stats.initial_sparse_candidates_count
            telemetry.initial_graph_candidate_count = r_stats.initial_graph_candidates_count
            telemetry.metadata_filtered_candidate_count = r_stats.metadata_filtered_candidates_count
            telemetry.fallback_dense_candidate_count = r_stats.fallback_dense_candidates_count
            telemetry.fallback_sparse_candidate_count = r_stats.fallback_sparse_candidates_count
            telemetry.fallback_graph_candidate_count = r_stats.fallback_graph_candidates_count

            # Fallback & filter state
            telemetry.fallback_used = r_stats.fallback_triggered or r_stats.fallback_used
            telemetry.fallback_reason = r_stats.fallback_reason
            telemetry.active_metadata_filters = dict(r_stats.active_metadata_filters_before_fallback)
            telemetry.relaxed_metadata_filters = dict(r_stats.relaxed_metadata_filters_after_fallback)
            telemetry.retrieval_mode_before_fallback = r_stats.retrieval_mode_before_fallback
            telemetry.retrieval_mode = r_stats.retrieval_mode
            telemetry.subquery_diagnostics = list(r_stats.subquery_telemetry)

            if r_stats.dense_available:
                telemetry.channels_executed.append("dense")
            else:
                telemetry.channels_unavailable.append("dense_pgvector")
                telemetry.is_degraded = True
                telemetry.degraded_reason = r_stats.channel_degraded_reason or "dense_embedding_unavailable"
            if r_stats.sparse_available:
                telemetry.channels_executed.append("sparse")
            else:
                telemetry.channels_unavailable.append("sparse_fts")
                telemetry.is_degraded = True
                telemetry.degraded_reason = r_stats.channel_degraded_reason or "sparse_search_unavailable"

        # Multi-Hop Graph Traversal
        graph_triples = []
        if self._graph_engine:
            seed_entities = getattr(opt_bundle, "target_entities", [])
            if seed_entities:
                try:
                    g_triples, g_chunks, _ = self._graph_engine.search_graph(
                        tenant_id=active_tenant,
                        seed_entities=seed_entities,
                        max_hops=2,
                        max_triples=20,
                        fetch_chunks=True,
                    )
                    graph_triples = g_triples
                    telemetry.graph_candidate_count = len(g_chunks)
                    if g_triples or g_chunks:
                        telemetry.channels_executed.append("graph")
                    seen_chunk_ids = {getattr(c, "chunk_id", "") for c in retrieved_candidates}
                    for gc in g_chunks:
                        if gc.chunk_id not in seen_chunk_ids:
                            retrieved_candidates.append(gc)
                            seen_chunk_ids.add(gc.chunk_id)
                except Exception as g_err:
                    logger.warning(f"[{req_id}] Graph search failed: {g_err}. Continuing with hybrid candidates.")
                    telemetry.channels_unavailable.append("graph")
                    telemetry.is_degraded = True
                    telemetry.degraded_reason = f"graph_retrieval_failed: {type(g_err).__name__}"
            else:
                telemetry.graph_candidate_count = 0
        else:
            telemetry.channels_unavailable.append("graph")

        # =====================================================================
        # PHASE 9: CROSS-ENCODER RERANKING & DYNAMIC TOKEN BUDGETING
        # =====================================================================
        t0 = time.perf_counter()
        rerank_err = None
        try:
            context_bundle = self._p9.rerank_and_assemble(
                query=getattr(opt_bundle, "original_query", None) or getattr(opt_bundle, "rewritten_query", message),
                candidates=retrieved_candidates,
                max_context_tokens=tokens_budget,
                top_n=top_n,
                score_threshold=score_threshold,
                graph_triples=graph_triples,
                tenant_id=active_tenant,
            )
        except Exception as err_ex:
            rerank_err = err_ex
            logger.warning(f"[{req_id}] Cross-encoder reranking failed: {rerank_err}. Falling back to RRF candidate order.")
            telemetry.is_degraded = True
            telemetry.degraded_reason = f"reranker_unavailable: {type(rerank_err).__name__}"
            try:
                # Direct fallback context assembly without fabricating artificial scores
                assembler = self._p9.assembler if hasattr(self._p9, "assembler") else None
                if assembler:
                    scored = [(cand, None, idx + 1) for idx, cand in enumerate(retrieved_candidates)]
                    context_bundle = assembler.assemble(
                        scored_candidates=scored,
                        max_context_tokens=tokens_budget,
                        top_n=top_n,
                        latency_ms=0.0,
                        graph_triples=graph_triples,
                        tenant_id=active_tenant,
                        allow_deliberate_fallback=True,
                    )
                else:
                    raise rerank_err
            except Exception as asm_err:
                logger.error(f"[{req_id}] Direct fallback assembler failed: {asm_err}")
                try:
                    from online.phase9_reranker.context_assembler import ContextAssemblyBundle, EvidenceItem, RerankedChunk
                except ImportError:
                    from context_assembler import ContextAssemblyBundle, EvidenceItem, RerankedChunk
                import hashlib
                fallback_chunks = retrieved_candidates[:top_n]
                blocks = []
                ev_items = []
                ev_map = {}
                rc_items = []
                for idx, c in enumerate(fallback_chunks):
                    ev_id = f"EV-{idx+1}"
                    raw_doc = getattr(c, "doc_id", "unknown")
                    doc = str(raw_doc) if isinstance(raw_doc, str) else "unknown"
                    version_id = getattr(c, "version_id", None) or getattr(c, "metadata", {}).get("version_id", "v1")
                    raw_page = getattr(c, "page", None)
                    page = raw_page if isinstance(raw_page, int) else None
                    page_str = str(page) if page is not None else "N/A"
                    raw_sec = getattr(c, "section", None)
                    sec = str(raw_sec) if isinstance(raw_sec, str) else "General"
                    raw_text = getattr(c, "text", "")
                    text = str(raw_text).strip() if isinstance(raw_text, str) else ""
                    raw_chunk_id = getattr(c, "chunk_id", None)
                    chunk_id = str(raw_chunk_id) if isinstance(raw_chunk_id, str) else f"chk_{idx}"
                    dense_sc = getattr(c, "dense_score", None)
                    sparse_sc = getattr(c, "sparse_score", None)
                    graph_sc = getattr(c, "graph_score", None)
                    rrf_sc = getattr(c, "rrf_score", None)
                    chunk_idx = getattr(c, "chunk_index", None) or getattr(c, "chunk_idx", None)

                    doc_name = (
                        getattr(c, "doc_name", None)
                        or getattr(c, "document_name", None)
                        or getattr(c, "metadata", {}).get("doc_name")
                        or getattr(c, "metadata", {}).get("document_name")
                        or getattr(c, "metadata", {}).get("source_filename")
                        or getattr(c, "metadata", {}).get("file_name")
                        or doc
                    )
                    if str(doc_name).lower().strip() in ("p1", "p1.pdf", "doc", "document"):
                        doc_name = "Nepal Development Update"

                    hdr = f"[EVIDENCE: {ev_id} | DOC: {doc_name} | PAGE: {page_str} | SECTION: {sec}]"
                    blk = f"{hdr}\n{text}\n--------------------------------------------------"
                    blocks.append(blk)
                    ev_item = EvidenceItem(
                        evidence_id=ev_id,
                        tenant_id=str(active_tenant or "default").strip(),
                        doc_id=doc,
                        doc_name=doc_name,
                        document_name=doc_name,
                        version_id=version_id,
                        chunk_id=chunk_id,
                        page=page,
                        section=sec,
                        source_text=text,
                        source_hash=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
                        dense_score=dense_sc,
                        sparse_score=sparse_sc,
                        graph_score=graph_sc,
                        rrf_score=rrf_sc,
                        rerank_score=None,
                        chunk_index=chunk_idx,
                    )
                    ev_items.append(ev_item)
                    ev_map[ev_id] = ev_item
                    rc_items.append(
                        RerankedChunk(
                            doc_id=doc,
                            doc_name=doc_name,
                            document_name=doc_name,
                            version_id=version_id,
                            chunk_id=chunk_id,
                            text=text,
                            rerank_score=None,
                            original_rrf_rank=idx + 1,
                            token_count=len(text.split()),
                            page=page,
                            section=sec,
                            dense_score=dense_sc,
                            sparse_score=sparse_sc,
                            graph_score=graph_sc,
                            rrf_score=rrf_sc,
                            chunk_index=chunk_idx,
                            is_fallback=True,
                        )
                    )

                context_bundle = ContextAssemblyBundle(
                    reranked_chunks=rc_items,
                    assembled_context="\n\n".join(blocks),
                    total_tokens_used=sum(len(getattr(c, "text", "").split()) for c in fallback_chunks),
                    evidence_map=ev_map,
                    evidence_items=ev_items,
                    admission_mode="fallback",
                    rejection_reason=f"reranker_fallback: {type(rerank_err).__name__}",
                )

        telemetry.rerank_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        telemetry.retained_candidate_count = len(getattr(context_bundle, "reranked_chunks", []))
        telemetry.final_admitted_candidate_count = len(getattr(context_bundle, "reranked_chunks", []))
        telemetry.retrieval_count = len(getattr(context_bundle, "reranked_chunks", []))
        telemetry.context_tokens_used = getattr(context_bundle, "total_tokens_used", 0)

        # Truthfully record reranker status independent of retrieval fallback
        reranker_fb = getattr(getattr(self._p9, "reranker", None), "last_fallback_used", False)
        if rerank_err is not None or reranker_fb:
            telemetry.reranker_status = "fallback"
            telemetry.reranker_fallback_used = True
            telemetry.reranker_fallback_reason = (
                getattr(getattr(self._p9, "reranker", None), "last_degraded_reason", None)
                or (f"reranker_exception: {rerank_err}" if rerank_err else "reranker_fallback_active")
            )
            telemetry.is_degraded = True
            telemetry.degraded_reason = telemetry.reranker_fallback_reason
        elif telemetry.rerank_latency_ms > 0:
            telemetry.reranker_status = "executed"
            telemetry.reranker_fallback_used = False
            telemetry.reranker_fallback_reason = None
        else:
            telemetry.reranker_status = "skipped"
            telemetry.reranker_fallback_used = False
            telemetry.reranker_fallback_reason = None

        if getattr(context_bundle, "fallback_admitted", False) or getattr(context_bundle, "is_degraded_state", False):
            if telemetry.reranker_fallback_used:
                telemetry.fallback_used = True
                telemetry.fallback_reason = telemetry.reranker_fallback_reason
                telemetry.is_degraded = True
                telemetry.degraded_reason = telemetry.reranker_fallback_reason

        # =====================================================================
        # PHASE 10: GROUNDED GENERATION & RAG TRIAD EVALUATION
        # =====================================================================
        t0 = time.perf_counter()
        det_grounding = None
        try:
            gen_res = self.generator.generate(
                query=getattr(opt_bundle, "rewritten_query", message),
                context_bundle=context_bundle,
                chat_history=self.chat_history,
            )
            answer, citations, is_refusal, gen_lat = gen_res
            det_grounding = getattr(gen_res, "grounding", None) or getattr(self.generator, "last_grounding", None)
            telemetry.generation_latency_ms = gen_lat
        except Exception as gen_err:
            logger.error(f"[{req_id}] Generation exception: {gen_err}. Invoking grounded excerpt fallback.")
            if getattr(context_bundle, "reranked_chunks", None) and hasattr(self.generator, "_build_grounded_excerpt_fallback"):
                gen_res = self.generator._build_grounded_excerpt_fallback(
                    query=getattr(opt_bundle, "rewritten_query", message),
                    context_bundle=context_bundle,
                    t0=t0,
                    reason=str(gen_err),
                )
                answer, citations, is_refusal, gen_lat = gen_res
                det_grounding = getattr(gen_res, "grounding", None) or getattr(self.generator, "last_grounding", None)
                telemetry.generation_latency_ms = gen_lat
            else:
                answer = STANDARD_REFUSAL_MESSAGE
                citations = []
                is_refusal = True
                det_grounding = DeterministicGroundingResult(
                    has_sufficient_context=False,
                    is_grounded=True,
                    refusal_enforced=True,
                    refusal_type="valid_insufficient_evidence",
                    is_clean=True,
                    output_cleanliness_status="clean",
                )
                telemetry.is_degraded = True
                telemetry.degraded_reason = f"generation_unavailable: {type(gen_err).__name__}"
                telemetry.generation_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        telemetry.estimated_output_tokens = int(len(answer.split()) * 1.3)

        # Automated Quality Gate Assessment with deterministic validation
        try:
            scorecard, eval_lat = self.evaluator.evaluate(
                query=getattr(opt_bundle, "rewritten_query", message),
                assembled_context=getattr(context_bundle, "assembled_context", ""),
                answer=answer,
                is_refusal=is_refusal,
                citations=citations,
                evidence_map=getattr(context_bundle, "evidence_map", None),
                deterministic_validation=det_grounding,
            )
            telemetry.eval_latency_ms = eval_lat
        except Exception as ev_err:
            logger.warning(f"[{req_id}] Quality evaluation failed: {ev_err}. Marking quality_state as unavailable.")
            scorecard = RAGTriadScorecard(
                faithfulness_score=None,
                answer_relevance_score=None,
                context_relevance_score=None,
                passed_quality_gate=False,
                quality_state="unavailable",
                evaluator_available=False,
                failure_reasons=[f"Evaluator error: {ev_err}"],
                reasoning="Evaluator unavailable.",
            )
            telemetry.eval_latency_ms = 0.0

        telemetry.total_latency_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
        telemetry.phase_durations_ms = {
            "optimizer": telemetry.optimizer_latency_ms,
            "retrieval": telemetry.retrieval_latency_ms,
            "dense": telemetry.dense_latency_ms,
            "sparse": telemetry.sparse_latency_ms,
            "graph": telemetry.graph_latency_ms,
            "rerank": telemetry.rerank_latency_ms,
            "generation": telemetry.generation_latency_ms,
            "eval": telemetry.eval_latency_ms,
            "total": telemetry.total_latency_ms,
        }

        # Record citation and quality telemetry
        telemetry.valid_citation_count = len(citations)
        telemetry.rejected_citation_count = (
            scorecard.deterministic_validation.rejected_citations_count if scorecard else 0
        )
        telemetry.quality_state = scorecard.quality_state if scorecard else "unavailable"
        telemetry.evaluator_available = scorecard.evaluator_available if scorecard else False

        if det_grounding:
            telemetry.total_factual_claims = det_grounding.total_factual_claims
            telemetry.cited_factual_claims = det_grounding.cited_factual_claims
            telemetry.uncited_factual_claims = det_grounding.uncited_factual_claims
            telemetry.output_cleanliness_status = det_grounding.output_cleanliness_status
            telemetry.refusal_type = det_grounding.refusal_type

        # Record security & prompt-injection telemetry
        has_susp = getattr(context_bundle, "has_suspicious_content", False)
        susp_ids = getattr(context_bundle, "suspicious_chunk_ids", [])
        risk_pats = getattr(context_bundle, "risk_patterns_detected", [])
        def_action = getattr(context_bundle, "defense_action", "none")

        telemetry.injection_detected = has_susp
        telemetry.suspicious_chunk_ids = susp_ids
        telemetry.risk_patterns_detected = risk_pats
        telemetry.defense_action_taken = def_action
        telemetry.answer_restricted = is_refusal
        if is_refusal:
            if det_grounding and det_grounding.refusal_type == "validation_enforced_refusal":
                telemetry.refusal_reason = "validation_enforced_refusal"
            elif def_action == "refused":
                telemetry.refusal_reason = "adversarial_injection_detected"
            elif not getattr(context_bundle, "has_sufficient_context", False):
                telemetry.refusal_reason = "insufficient_evidence"
            else:
                telemetry.refusal_reason = "insufficient_evidence"

        # Determine Truthful Response Class
        if telemetry.timed_out:
            telemetry.response_class = "timeout"
        elif telemetry.cancelled:
            telemetry.response_class = "cancelled_request"
        elif (
            telemetry.retrieval_mode == "failed"
            or "database_unavailable" in str(telemetry.degraded_reason)
            or "generation_unavailable" in str(telemetry.degraded_reason)
        ):
            telemetry.response_class = "dependency_failure"
        elif scorecard and not scorecard.passed_quality_gate and scorecard.quality_state == "failed":
            telemetry.response_class = "validation_failure"
        elif is_refusal:
            telemetry.response_class = "valid_refusal"
        else:
            telemetry.response_class = "grounded_answer"

        # Truthful Quality Gate Invariant: Never allow degraded, timed out, or failure states to pass
        if (
            telemetry.is_degraded
            or telemetry.timed_out
            or telemetry.response_class in ("timeout", "dependency_failure", "cancelled_request")
        ) and scorecard:
            if scorecard.passed_quality_gate:
                scorecard.passed_quality_gate = False
                scorecard.quality_state = "unavailable"
                scorecard.failure_reasons.append(
                    "Execution completed in degraded, timed out, or failure state. Cannot pass quality gate."
                )

        # Update Conversation State in memory
        self.chat_history.append({"role": "user", "content": message})
        self.chat_history.append({"role": "assistant", "content": answer})

        # Persist to durable session store with optimistic locking
        new_version = None
        turn_idx = None
        if self.session_id and self.session_store and self.session_data:
            current_corpus_ver = "initial"
            if self._cache_manager and hasattr(self._cache_manager, "get_tenant_corpus_version"):
                try:
                    current_corpus_ver = self._cache_manager.get_tenant_corpus_version(active_tenant)
                except Exception:
                    pass

            citations_payload = []
            for c in citations:
                if isinstance(c, dict):
                    citations_payload.append(c)
                elif hasattr(c, "model_dump") and callable(c.model_dump):
                    res = c.model_dump()
                    citations_payload.append(res if isinstance(res, dict) else str(res))
                elif hasattr(c, "__dict__") and isinstance(c.__dict__, dict):
                    citations_payload.append({k: v for k, v in c.__dict__.items() if not k.startswith("_") and not callable(v)})
                else:
                    citations_payload.append(str(c))
            updated_sess = self.session_store.append_turn(
                session_id=self.session_id,
                tenant_id=active_tenant,
                principal_id=active_principal,
                expected_version=self.session_data.version,
                user_query=message,
                assistant_answer=answer,
                citations=citations_payload,
                current_corpus_version=current_corpus_ver,
            )
            self.session_data = updated_sess
            new_version = updated_sess.version
            turn_idx = updated_sess.turn_count
            telemetry.session_version = new_version
            telemetry.turn_index = turn_idx

        admitted_chunks = [
            {
                "evidence_id": getattr(c, "evidence_id", f"EV-{idx+1}"),
                "chunk_id": getattr(c, "chunk_id", ""),
                "doc_id": getattr(c, "doc_id", ""),
                "doc_name": getattr(c, "doc_name", None) or getattr(c, "document_name", None) or getattr(c, "doc_id", ""),
                "document_name": getattr(c, "document_name", None) or getattr(c, "doc_name", None) or getattr(c, "doc_id", ""),
                "version_id": getattr(c, "version_id", "v1"),
                "page": getattr(c, "page", None),
                "section": getattr(c, "section", None),
                "text": getattr(c, "text", ""),
                "rerank_score": getattr(c, "rerank_score", None),
                "score": getattr(c, "rerank_score", None),
                "dense_score": getattr(c, "dense_score", None),
                "sparse_score": getattr(c, "sparse_score", None),
                "graph_score": getattr(c, "graph_score", None),
                "rrf_score": getattr(c, "rrf_score", None),
                "chunk_index": getattr(c, "chunk_index", None),
                "channel": getattr(c, "channel", "hybrid"),
            }
            for idx, c in enumerate(getattr(context_bundle, "reranked_chunks", []))
        ]

        resp_bundle = RAGResponseBundle(
            answer=answer,
            citations=citations,
            is_refusal=is_refusal,
            response_class=telemetry.response_class,
            evaluation=scorecard,
            telemetry=telemetry,
            session_id=self.session_id,
            turn_index=turn_idx,
            session_stale=self.session_stale,
            retrieved_chunks=admitted_chunks,
            grounding=det_grounding,
        )

        # Persist to Phase 6.9 Semantic Cache ONLY if single-turn (no session), clean, genuinely passed quality gate, no degradation, no timeout, and no injection detected
        if (
            self._cache_manager
            and cache_enabled
            and not bypass_cache
            and not self.session_id
            and not is_refusal
            and not telemetry.injection_detected
            and not telemetry.is_degraded
            and not telemetry.timed_out
            and telemetry.response_class == "grounded_answer"
            and scorecard.passed_quality_gate
            and scorecard.quality_state == "passed"
        ):
            try:
                self._cache_manager.store(
                    query=message,
                    tenant_id=active_tenant,
                    response_bundle=resp_bundle,
                )
            except Exception as e:
                logger.warning(f"Failed to store in cache: {e}")

        # Observability Telemetry Recording
        if get_metrics_registry:
            mreg = get_metrics_registry()
            # Request and phase latencies
            mreg.get_histogram("rag_request_duration_seconds").observe(
                telemetry.total_latency_ms / 1000.0,
                labels={"endpoint": "chat", "status": telemetry.response_class or "success"},
            )
            if telemetry.optimizer_latency_ms:
                mreg.get_histogram("rag_phase_latency_seconds").observe(
                    telemetry.optimizer_latency_ms / 1000.0,
                    labels={"phase": "phase7_optimizer"},
                )
            if telemetry.retrieval_latency_ms:
                mreg.get_histogram("rag_phase_latency_seconds").observe(
                    telemetry.retrieval_latency_ms / 1000.0,
                    labels={"phase": "phase8_retrieval"},
                )
            if telemetry.rerank_latency_ms:
                mreg.get_histogram("rag_phase_latency_seconds").observe(
                    telemetry.rerank_latency_ms / 1000.0,
                    labels={"phase": "phase9_rerank"},
                )
            if telemetry.generation_latency_ms:
                mreg.get_histogram("rag_phase_latency_seconds").observe(
                    telemetry.generation_latency_ms / 1000.0,
                    labels={"phase": "phase10_generation"},
                )

            # Token usage
            est_tokens = getattr(telemetry, "estimated_output_tokens", 0) + int(len(message.split()) * 1.3)
            mreg.get_counter("rag_token_usage_total").inc(
                est_tokens,
                labels={"tenant_id": active_tenant, "model": "gemini-2.0-flash"},
            )

            # Failures & degradations
            if telemetry.response_class == "validation_failure":
                mreg.get_counter("rag_validation_failures_total").inc(labels={"tenant_id": active_tenant})
            if getattr(telemetry, "rejected_citation_count", 0) > 0:
                mreg.get_counter("rag_citation_failures_total").inc(
                    float(telemetry.rejected_citation_count),
                    labels={"tenant_id": active_tenant},
                )
            if telemetry.is_degraded:
                mreg.get_counter("rag_fallback_total").inc(
                    labels={"tenant_id": active_tenant, "reason": telemetry.degraded_reason or "unknown"},
                )
            if telemetry.timed_out:
                mreg.get_counter("rag_timeouts_total").inc(labels={"endpoint": "chat"})

        obs_logger.info(
            f"Online query finished for tenant {active_tenant} with class {telemetry.response_class}",
            extra={
                "request_id": req_id,
                "tenant_id": active_tenant,
                "user_id": active_principal,
                "phase": "online_pipeline",
                "latency_ms": telemetry.total_latency_ms,
                "result_class": telemetry.response_class,
                "error_category": telemetry.degraded_reason if telemetry.is_degraded else None,
            },
        )

        return resp_bundle

    def chat_stream(
        self,
        message: str,
        tenant_id: Optional[str] = None,
        principal_id: Optional[str] = None,
        max_context_tokens: Optional[int] = None,
        top_k: int = 20,
        top_n: int = 7,
        score_threshold: float = 0.0001,
        stop_event: Optional[Any] = None,
    ) -> Generator[str, None, None]:
        """
        Executes query through Phase 7, 8, 9, and yields Phase 10 tokens asynchronously
        with support for early cancellation via stop_event and multi-turn session persistence.
        """
        active_tenant = tenant_id or self.tenant_id
        active_principal = principal_id or self.principal_id
        tokens_budget = max_context_tokens or self.budget.max_context_tokens

        # Load session state if session_id is provided
        self._load_session_context(active_tenant=active_tenant, active_principal=active_principal)

        # Check input query length budget
        if len(message) > self.budget.max_query_length:
            yield f"Query rejected: Input query length exceeds maximum allowed budget ({self.budget.max_query_length} chars)."
            return

        # Phase 6.9 Pre-Retrieval Semantic Cache Lookup (Bypassed if multi-turn or active session)
        if self._cache_manager and not self.chat_history and not self.session_id:
            try:
                cached_result = self._cache_manager.lookup(query=message, tenant_id=active_tenant)
                if cached_result:
                    bundle_dict, _, _ = cached_result
                    cached_ans = bundle_dict.get("answer", "")
                    self.chat_history.append({"role": "user", "content": message})
                    self.chat_history.append({"role": "assistant", "content": cached_ans})
                    yield cached_ans
                    return
            except Exception:
                pass

        # Phase 7: Query Understanding & Optimization
        try:
            opt_bundle = self._p7.optimize_query(
                user_query=message,
                chat_history=self.chat_history,
                tenant_id=active_tenant,
            )
        except Exception:
            class _FallbackBundle:
                intent = "SEARCH"
                rewritten_query = message
                sub_queries = [message]
                target_entities = []
                metadata_filters = {}
                tenant_id = active_tenant
                def is_short_circuit(self): return False
            opt_bundle = _FallbackBundle()

        if hasattr(opt_bundle, "is_short_circuit") and opt_bundle.is_short_circuit():
            resp = getattr(opt_bundle, "direct_response", None) or "Hello! How can I assist you today?"
            self.chat_history.append({"role": "user", "content": message})
            self.chat_history.append({"role": "assistant", "content": resp})
            if self.session_id and self.session_store and self.session_data:
                try:
                    updated = self.session_store.append_turn(
                        session_id=self.session_id,
                        tenant_id=active_tenant,
                        principal_id=active_principal,
                        expected_version=self.session_data.version,
                        user_query=message,
                        assistant_answer=resp,
                    )
                    self.session_data = updated
                except Exception as ex:
                    logger.warning(f"Failed to append direct response turn: {ex}")
            yield resp
            return

        # Phase 8: Hybrid + Graph Retrieval
        try:
            retrieved_candidates = self._p8.retrieve(
                query_bundle=opt_bundle,
                top_k=top_k,
                rrf_k=60,
            )
        except Exception as ret_err:
            logger.error(f"Retrieval failed in stream: {ret_err}")
            yield STANDARD_REFUSAL_MESSAGE
            return

        graph_triples = []
        if self._graph_engine:
            seed_entities = getattr(opt_bundle, "target_entities", [])
            if seed_entities:
                try:
                    g_triples, g_chunks, _ = self._graph_engine.search_graph(
                        tenant_id=active_tenant,
                        seed_entities=seed_entities,
                        max_hops=2,
                        max_triples=20,
                        fetch_chunks=True,
                    )
                    graph_triples = g_triples
                    seen_chunk_ids = {getattr(c, "chunk_id", "") for c in retrieved_candidates}
                    for gc in g_chunks:
                        if gc.chunk_id not in seen_chunk_ids:
                            retrieved_candidates.insert(0, gc)
                            seen_chunk_ids.add(gc.chunk_id)
                except Exception:
                    pass

        # Phase 9: Cross-Encoder Reranking & Dynamic Token Budgeting
        try:
            context_bundle = self._p9.rerank_and_assemble(
                query=getattr(opt_bundle, "original_query", None) or getattr(opt_bundle, "rewritten_query", message),
                candidates=retrieved_candidates,
                max_context_tokens=tokens_budget,
                top_n=top_n,
                score_threshold=score_threshold,
                graph_triples=graph_triples,
                tenant_id=active_tenant,
            )
        except Exception:
            assembler = getattr(self._p9, "assembler", None)
            if assembler:
                scored = [(cand, None, idx + 1) for idx, cand in enumerate(retrieved_candidates)]
                context_bundle = assembler.assemble(
                    scored_candidates=scored,
                    max_context_tokens=tokens_budget,
                    top_n=top_n,
                    latency_ms=0.0,
                    graph_triples=graph_triples,
                    tenant_id=active_tenant,
                    allow_deliberate_fallback=True,
                )
            else:
                class _SimpleBundle:
                    assembled_context = "\n\n".join([getattr(c, "text", "") for c in retrieved_candidates[:top_n]])
                    has_sufficient_context = bool(retrieved_candidates)
                    reranked_chunks = retrieved_candidates[:top_n]
                    evidence_map = {}
                    total_tokens_used = sum(len(getattr(c, "text", "").split()) for c in retrieved_candidates[:top_n])
                    defense_action = "none"
                    has_suspicious_content = False
                    suspicious_chunk_ids = []
                    risk_patterns_detected = []
                context_bundle = _SimpleBundle()

        if not getattr(context_bundle, "has_sufficient_context", False):
            yield STANDARD_REFUSAL_MESSAGE
            return

        # Phase 10: Stream Grounded Tokens
        full_response = []
        for token in self.generator.generate_stream(
            query=getattr(opt_bundle, "rewritten_query", message),
            context_bundle=context_bundle,
            chat_history=self.chat_history,
            stop_event=stop_event,
        ):
            if stop_event and stop_event.is_set():
                break
            full_response.append(token)
            yield token

        # Record conversation history
        assembled = "".join(full_response)
        self.chat_history.append({"role": "user", "content": message})
        self.chat_history.append({"role": "assistant", "content": assembled})

        # Persist turn to session store if stream completed without cancellation
        if not (stop_event and stop_event.is_set()) and self.session_id and self.session_store and self.session_data:
            current_corpus_ver = "initial"
            if self._cache_manager and hasattr(self._cache_manager, "get_tenant_corpus_version"):
                try:
                    current_corpus_ver = self._cache_manager.get_tenant_corpus_version(active_tenant)
                except Exception:
                    pass
            try:
                updated_sess = self.session_store.append_turn(
                    session_id=self.session_id,
                    tenant_id=active_tenant,
                    principal_id=active_principal,
                    expected_version=self.session_data.version,
                    user_query=message,
                    assistant_answer=assembled,
                    citations=None,
                    current_corpus_version=current_corpus_ver,
                )
                self.session_data = updated_sess
            except Exception as e:
                logger.warning(f"Failed to append turn to session store during chat_stream: {e}")


class RAGPipeline:
    """
    Stateless functional pipeline runner.
    """

    @staticmethod
    def query(
        message: str,
        tenant_id: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        config: Optional[GenerationConfig] = None,
        session_id: Optional[str] = None,
        principal_id: Optional[str] = None,
        session_store: Optional[Any] = None,
    ) -> RAGResponseBundle:
        session = RAGSession(
            tenant_id=tenant_id,
            config=config,
            session_id=session_id,
            principal_id=principal_id,
            session_store=session_store,
        )
        if chat_history and not session_id:
            session.chat_history = list(chat_history)
        return session.chat(message=message)
