"""
Enterprise Hybrid Retrieval Engine.

Orchestrates Multi-Channel Search (Dense Semantic HNSW + Sparse Lexical tsvector + GraphRAG)
and Reciprocal Rank Fusion (RRF) with Multi-Tenant Isolation, Filter Validation, and Adaptive Fallback.
"""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import psycopg2
from pgvector.psycopg2 import register_vector

try:
    from .config import RetrievalConfig
    from .dense_search import (
        async_execute_dense_search,
        execute_dense_search,
        get_query_embedding,
    )
    from .filter_validator import (
        has_optional_filters,
        relax_optional_filters,
        validate_metadata_filters,
    )
    from .rrf import aggregate_subquery_results, compute_adaptive_weights, reciprocal_rank_fusion
    from .schemas import HybridSearchResult, RetrievalStats
    from .sparse_search import async_execute_sparse_search, execute_sparse_search
except (ImportError, ValueError):
    from config import RetrievalConfig
    from dense_search import (
        async_execute_dense_search,
        execute_dense_search,
        get_query_embedding,
    )
    from filter_validator import (
        has_optional_filters,
        relax_optional_filters,
        validate_metadata_filters,
    )
    from rrf import aggregate_subquery_results, compute_adaptive_weights, reciprocal_rank_fusion
    from schemas import HybridSearchResult, RetrievalStats
    from sparse_search import async_execute_sparse_search, execute_sparse_search

logger = logging.getLogger(__name__)


class DatabaseUnavailableError(RuntimeError):
    """Raised when primary PostgreSQL or pgvector storage is unreachable."""
    pass


class CandidateList(list):
    """List subclass allowing dynamic telemetry attributes such as retrieval_stats."""
    retrieval_stats: Any = None


def aggregate_retrieval_stats(
    subquery_stats: List[RetrievalStats],
    final_fused_count: int,
) -> RetrievalStats:
    """
    Aggregates telemetry across multiple subqueries.
    Sums latencies and candidate counts while preserving per-subquery diagnostics.
    """
    if not subquery_stats:
        return RetrievalStats()
    if len(subquery_stats) == 1:
        s0 = subquery_stats[0]
        s0.final_fused_candidates_count = final_fused_count
        s0.fused_results_count = final_fused_count
        s0.subquery_telemetry = [s0.model_dump() if hasattr(s0, "model_dump") else s0.__dict__]
        return s0

    agg = RetrievalStats()
    agg.embedding_latency_ms = round(sum(s.embedding_latency_ms for s in subquery_stats), 2)
    agg.dense_latency_ms = round(sum(s.dense_latency_ms for s in subquery_stats), 2)
    agg.sparse_latency_ms = round(sum(s.sparse_latency_ms for s in subquery_stats), 2)
    agg.graph_latency_ms = round(sum(s.graph_latency_ms for s in subquery_stats), 2)
    agg.fusion_latency_ms = round(sum(s.fusion_latency_ms for s in subquery_stats), 2)
    agg.db_total_latency_ms = round(sum(s.db_total_latency_ms for s in subquery_stats), 2)
    agg.total_latency_ms = round(sum(s.total_latency_ms for s in subquery_stats), 2)

    agg.initial_dense_candidates_count = sum(s.initial_dense_candidates_count for s in subquery_stats)
    agg.initial_sparse_candidates_count = sum(s.initial_sparse_candidates_count for s in subquery_stats)
    agg.initial_graph_candidates_count = sum(s.initial_graph_candidates_count for s in subquery_stats)
    agg.metadata_filtered_candidates_count = sum(s.metadata_filtered_candidates_count for s in subquery_stats)

    agg.fallback_dense_candidates_count = sum(s.fallback_dense_candidates_count for s in subquery_stats)
    agg.fallback_sparse_candidates_count = sum(s.fallback_sparse_candidates_count for s in subquery_stats)
    agg.fallback_graph_candidates_count = sum(s.fallback_graph_candidates_count for s in subquery_stats)

    agg.dense_candidates_raw_count = sum(s.dense_candidates_raw_count for s in subquery_stats)
    agg.dense_candidates_filtered_count = sum(s.dense_candidates_filtered_count for s in subquery_stats)
    agg.dense_candidates_count = sum(s.dense_candidates_count for s in subquery_stats)
    agg.sparse_candidates_raw_count = sum(s.sparse_candidates_raw_count for s in subquery_stats)
    agg.sparse_candidates_filtered_count = sum(s.sparse_candidates_filtered_count for s in subquery_stats)
    agg.sparse_candidates_count = sum(s.sparse_candidates_count for s in subquery_stats)
    agg.graph_candidates_count = sum(s.graph_candidates_count for s in subquery_stats)

    agg.final_fused_candidates_count = final_fused_count
    agg.fused_results_count = final_fused_count

    agg.dense_available = all(s.dense_available for s in subquery_stats)
    agg.sparse_available = all(s.sparse_available for s in subquery_stats)
    agg.graph_available = any(s.graph_available for s in subquery_stats)
    agg.graph_traversal_failed = any(getattr(s, "graph_traversal_failed", False) for s in subquery_stats)
    agg.graph_traversal_status = next(
        (getattr(s, "graph_traversal_status", "not_executed") for s in subquery_stats if getattr(s, "graph_traversal_status", "not_executed") != "not_executed"),
        "not_executed"
    )
    agg.graph_error = next((getattr(s, "graph_error", None) for s in subquery_stats if getattr(s, "graph_error", None)), None)

    # Honest retrieval mode determination
    if agg.dense_available and agg.sparse_available:
        agg.retrieval_mode = "hybrid"
    elif agg.sparse_available:
        agg.retrieval_mode = "sparse_only"
    elif agg.dense_available:
        agg.retrieval_mode = "dense_only"
    else:
        agg.retrieval_mode = "failed"

    # Modes before fallback
    if any(s.retrieval_mode_before_fallback == "hybrid" for s in subquery_stats):
        agg.retrieval_mode_before_fallback = "hybrid"
    else:
        agg.retrieval_mode_before_fallback = subquery_stats[0].retrieval_mode_before_fallback

    # Fallback tracking
    agg.fallback_triggered = any(s.fallback_triggered for s in subquery_stats)
    agg.fallback_used = agg.fallback_triggered
    fb_reasons = [s.fallback_reason for s in subquery_stats if s.fallback_reason]
    agg.fallback_reason = "; ".join(dict.fromkeys(fb_reasons)) if fb_reasons else None

    # Filter states
    for s in subquery_stats:
        if s.active_metadata_filters_before_fallback:
            agg.active_metadata_filters_before_fallback.update(s.active_metadata_filters_before_fallback)
        if s.relaxed_metadata_filters_after_fallback:
            agg.relaxed_metadata_filters_after_fallback.update(s.relaxed_metadata_filters_after_fallback)

    # Channel degradation
    agg.channel_degraded = any(s.channel_degraded for s in subquery_stats)
    deg_reasons = [s.channel_degraded_reason for s in subquery_stats if s.channel_degraded_reason]
    agg.channel_degraded_reason = "; ".join(dict.fromkeys(deg_reasons)) if deg_reasons else None

    agg.hnsw_ef_search_used = max((s.hnsw_ef_search_used or 0) for s in subquery_stats) or None
    agg.hnsw_iterative_scan_used = subquery_stats[0].hnsw_iterative_scan_used

    # Per-subquery diagnostics
    agg.subquery_telemetry = [
        s.model_dump() if hasattr(s, "model_dump") else s.__dict__
        for s in subquery_stats
    ]
    return agg



class HybridRetriever:
    """
    Production Hybrid Retrieval Engine for Multi-Tenant Enterprise RAG.
    """

    def __init__(self, config: Optional[RetrievalConfig] = None) -> None:
        self.config = config or RetrievalConfig()
        self._gemini_client = None
        self._init_gemini_client()
        self._sync_pool = None

    def _init_gemini_client(self) -> None:
        """Initializes Google GenAI client for embedding generation."""
        api_key = self.config.gemini_api_key
        if not api_key:
            logger.warning("[RETRIEVER] GEMINI_API_KEY not found. Dense search will require pre-embedded vectors.")
            return

        try:
            from google import genai
            self._gemini_client = genai.Client(api_key=api_key)
        except Exception as e:
            logger.warning(f"[RETRIEVER] Failed to initialize Google GenAI Client: {e}")
            self._gemini_client = None

    def _get_sync_pool(self):
        if not getattr(self, '_sync_pool', None):
            from psycopg2.pool import ThreadedConnectionPool
            kwargs = self.config.get_connection_kwargs()
            self._sync_pool = ThreadedConnectionPool(minconn=1, maxconn=20, **kwargs)
        return self._sync_pool

    def _get_connection(self, tenant_id: Optional[str] = None):
        """Acquires a pooled connection, registers pgvector, and sets tenant RLS context."""
        pool = self._get_sync_pool()
        conn = pool.getconn()
        register_vector(conn)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT set_config('app.current_tenant', %s, false), "
                    "set_config('app.is_platform_admin', 'false', false), "
                    "set_config('app.is_admin', 'false', false);",
                    (str(tenant_id).strip() if tenant_id else "",)
                )
        except Exception as e:
            logger.warning(f"[RETRIEVER] Failed to set tenant RLS context on connection: {e}")
        return conn
        
    def _release_connection(self, conn):
        """Cleans and resets tenant context before returning connection to pool."""
        if getattr(self, '_sync_pool', None) and conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT set_config('app.current_tenant', '', false), "
                        "set_config('app.is_platform_admin', 'false', false), "
                        "set_config('app.is_admin', 'false', false);"
                    )
                conn.commit()
            except Exception:
                pass
            self._sync_pool.putconn(conn)

    def retrieve_single_query(
        self,
        conn: Any,
        query_text: str,
        tenant_id: str,
        metadata_filters: Optional[Dict[str, Any]] = None,
        graph_candidates: Optional[List[Dict[str, Any]]] = None,
        top_k: int = 20,
        rrf_k: int = 60,
    ) -> Tuple[List[HybridSearchResult], RetrievalStats]:
        """
        Executes multi-channel retrieval and RRF fusion for an individual search string.
        Includes filter sanitization, HNSW tuning, and deliberate channel/filter fallback.
        """
        stats = RetrievalStats()
        t_start = time.perf_counter()

        # 1. Sanitize and validate metadata filters
        active_filters = validate_metadata_filters(metadata_filters)
        active_filters["tenant_id"] = tenant_id

        # 2. Dense Vector Generation & Search
        dense_candidates = []
        query_vector = None
        try:
            t0 = time.perf_counter()
            query_vector = get_query_embedding(query_text, self.config, client=self._gemini_client)
            stats.embedding_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            t0 = time.perf_counter()
            dense_candidates = execute_dense_search(
                conn=conn,
                query_vector=query_vector,
                tenant_id=tenant_id,
                metadata_filters=active_filters,
                limit=self.config.candidate_pool_size,
                config=self.config,
            )
            stats.dense_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            stats.dense_available = True
        except Exception as dense_err:
            logger.warning(f"[RETRIEVER] Dense vector channel failed/unavailable: {dense_err}. Degraded to sparse-only.")
            try:
                conn.rollback()
            except Exception:
                pass
            err_cls = getattr(dense_err, "error_class", type(dense_err).__name__)
            stats.dense_available = False
            stats.dense_latency_ms = 0.0
            stats.channel_degraded = True
            stats.channel_degraded_reason = f"Dense retrieval unavailable: {err_cls}"
            stats.fallback_triggered = True
            stats.fallback_reason = f"Dense retrieval unavailable: {err_cls}"

        stats.initial_dense_candidates_count = len(dense_candidates)
        stats.dense_candidates_raw_count = len(dense_candidates)
        stats.dense_candidates_filtered_count = len(dense_candidates)
        stats.dense_candidates_count = len(dense_candidates)

        # 3. Database Retrieval Channels
        t_db_start = time.perf_counter()

        # Channel B: Sparse Lexical Search
        sparse_candidates = []
        try:
            t0 = time.perf_counter()
            sparse_candidates = execute_sparse_search(
                conn=conn,
                query_text=query_text,
                tenant_id=tenant_id,
                metadata_filters=active_filters,
                limit=self.config.candidate_pool_size,
                config=self.config,
            )
            stats.sparse_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            stats.sparse_available = True
        except Exception as sparse_err:
            logger.warning(f"[RETRIEVER] Sparse lexical channel failed: {sparse_err}")
            try:
                conn.rollback()
            except Exception:
                pass
            stats.sparse_available = False
            stats.sparse_latency_ms = 0.0
            stats.channel_degraded = True
            stats.channel_degraded_reason = f"Sparse lexical channel failed: {type(sparse_err).__name__}"

        stats.initial_sparse_candidates_count = len(sparse_candidates)
        stats.sparse_candidates_raw_count = len(sparse_candidates)
        stats.sparse_candidates_filtered_count = len(sparse_candidates)
        stats.sparse_candidates_count = len(sparse_candidates)

        stats.initial_graph_candidates_count = len(graph_candidates) if graph_candidates else 0
        stats.graph_candidates_count = stats.initial_graph_candidates_count
        stats.graph_available = bool(graph_candidates)
        stats.metadata_filtered_candidates_count = (
            stats.initial_dense_candidates_count
            + stats.initial_sparse_candidates_count
            + stats.initial_graph_candidates_count
        )
        stats.db_total_latency_ms = round((time.perf_counter() - t_db_start) * 1000.0, 2)

        # Determine honest retrieval mode
        if stats.dense_available and stats.sparse_available:
            stats.retrieval_mode = "hybrid"
        elif stats.sparse_available:
            stats.retrieval_mode = "sparse_only"
        elif stats.dense_available:
            stats.retrieval_mode = "dense_only"
        else:
            stats.retrieval_mode = "failed"
        stats.retrieval_mode_before_fallback = stats.retrieval_mode

        # 4. Reciprocal Rank Fusion with Dynamic Adaptive Weights
        t0 = time.perf_counter()
        is_sparse_fallback = bool(sparse_candidates and all(c.get("is_fallback", False) for c in sparse_candidates))
        dense_w, sparse_w, graph_w = compute_adaptive_weights(
            query_text,
            base_dense=getattr(self.config, "dense_weight", 1.0),
            base_sparse=getattr(self.config, "sparse_weight", 1.0),
            base_graph=getattr(self.config, "graph_weight", 1.0),
            enable_adaptive=getattr(self.config, "enable_adaptive_weights", True),
            is_sparse_fallback=is_sparse_fallback,
        )
        if not stats.dense_available:
            dense_w = 0.0
        if not stats.sparse_available:
            sparse_w = 0.0
        if not stats.graph_available:
            graph_w = 0.0

        stats.dense_weight = dense_w
        stats.sparse_weight = sparse_w
        stats.graph_weight = graph_w

        fused = reciprocal_rank_fusion(
            dense_results=dense_candidates,
            sparse_results=sparse_candidates,
            graph_results=graph_candidates,
            top_k=top_k,
            rrf_k=rrf_k,
            dense_weight=dense_w,
            sparse_weight=sparse_w,
            graph_weight=graph_w,
        )

        # 5. Deliberate Fallback Policy:
        # If filtered retrieval produced insufficient candidates and optional metadata filters were active,
        # retry search without optional metadata filters while KEEPING TENANT ISOLATION STRICTLY INTACT.
        if (
            len(fused) < self.config.min_expected_candidates
            and has_optional_filters(active_filters)
            and self.config.filter_fallback_policy == "relax_metadata_keep_tenant"
        ):
            logger.info(
                f"[RETRIEVER] Filtered retrieval yielded only {len(fused)} candidates; "
                "triggering deliberate fallback by relaxing optional filters while keeping tenant_id."
            )
            relaxed_filters = relax_optional_filters(active_filters)
            relaxed_filters["tenant_id"] = tenant_id

            stats.active_metadata_filters_before_fallback = dict(active_filters)
            stats.relaxed_metadata_filters_after_fallback = dict(relaxed_filters)

            fallback_dense = []
            if stats.dense_available and query_vector:
                try:
                    fallback_dense = execute_dense_search(
                        conn=conn,
                        query_vector=query_vector,
                        tenant_id=tenant_id,
                        metadata_filters=relaxed_filters,
                        limit=self.config.candidate_pool_size,
                        config=self.config,
                    )
                except Exception:
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                    fallback_dense = []

            fallback_sparse = []
            if stats.sparse_available:
                try:
                    fallback_sparse = execute_sparse_search(
                        conn=conn,
                        query_text=query_text,
                        tenant_id=tenant_id,
                        metadata_filters=relaxed_filters,
                        limit=self.config.candidate_pool_size,
                        config=self.config,
                    )
                except Exception:
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                    fallback_sparse = []

            stats.fallback_dense_candidates_count = len(fallback_dense)
            stats.fallback_sparse_candidates_count = len(fallback_sparse)
            stats.fallback_graph_candidates_count = 0

            # Update overall candidate counts to reflect total retrieved across initial + fallback
            stats.dense_candidates_count = stats.initial_dense_candidates_count + stats.fallback_dense_candidates_count
            stats.sparse_candidates_count = stats.initial_sparse_candidates_count + stats.fallback_sparse_candidates_count

            fallback_fused = reciprocal_rank_fusion(
                dense_results=fallback_dense,
                sparse_results=fallback_sparse,
                graph_results=graph_candidates,
                top_k=top_k,
                rrf_k=rrf_k,
                dense_weight=dense_w,
                sparse_weight=sparse_w,
                graph_weight=graph_w,
            )

            # Combine initial filtered hits (prioritized) with fallback hits using stable (tenant, doc, version, chunk) key
            seen_keys = {(r.tenant_id, r.doc_id, str(getattr(r, "version_id", None) or "v1"), r.chunk_id) for r in fused}
            for fb_item in fallback_fused:
                key = (fb_item.tenant_id, fb_item.doc_id, str(getattr(fb_item, "version_id", None) or "v1"), fb_item.chunk_id)
                if key not in seen_keys:
                    fused.append(fb_item)
                    seen_keys.add(key)

            fused = fused[:top_k]
            stats.fallback_triggered = True
            stats.fallback_used = True
            stats.fallback_reason = "Relaxed metadata filters to avoid recall starvation; tenant isolation maintained."

        stats.fusion_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stats.fused_results_count = len(fused)
        stats.final_fused_candidates_count = len(fused)
        stats.hnsw_ef_search_used = max(self.config.hnsw_ef_search, self.config.candidate_pool_size * self.config.hnsw_overfetch_factor)
        stats.hnsw_iterative_scan_used = self.config.hnsw_iterative_scan
        stats.total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        return fused, stats


    def retrieve(
        self,
        query_bundle: Any,
        top_k: int = 20,
        rrf_k: int = 60,
    ) -> List[HybridSearchResult]:
        """
        Main entrypoint accepting an OptimizedQueryBundle from Phase 7.
        Short-circuits immediately on CHITCHAT or OUT_OF_SCOPE.
        Aggregates multiple sub-queries with deduplication and RRF fusion.
        """
        if getattr(query_bundle, "intent", None) in ("CHITCHAT", "OUT_OF_SCOPE"):
            logger.info(f"[RETRIEVER] Short-circuiting query with intent '{query_bundle.intent}'")
            return []

        filters = getattr(query_bundle, "metadata_filters", {}) or {}
        if hasattr(filters, "to_dict"):
            filters = filters.to_dict()
        tenant_id = getattr(query_bundle, "tenant_id", None)
        if not tenant_id and isinstance(filters, dict):
            tenant_id = filters.get("tenant_id")

        if not tenant_id or not str(tenant_id).strip():
            raise ValueError(
                "Multi-Tenant Isolation Error: 'tenant_id' is missing from query_bundle. "
                "Retrieval cannot proceed without strict tenant isolation."
            )
        tenant_id = str(tenant_id).strip()

        # Extract queries: ALWAYS prioritize original_query first, rewrites are supplemental
        orig_q = getattr(query_bundle, "original_query", None) or getattr(query_bundle, "user_query", None) or ""
        rewritten_q = getattr(query_bundle, "rewritten_query", "") or ""
        raw_sub = getattr(query_bundle, "sub_queries", []) or getattr(query_bundle, "subqueries", []) or []

        assembled_queries: List[str] = []
        seen_norm_queries: Set[str] = set()

        def _add_query(q_str: Optional[str]):
            if not q_str or not str(q_str).strip():
                return
            cleaned = str(q_str).strip()
            norm = " ".join(cleaned.lower().split())
            if norm not in seen_norm_queries:
                seen_norm_queries.add(norm)
                assembled_queries.append(cleaned)

        _add_query(orig_q)
        _add_query(rewritten_q)
        for sq in raw_sub:
            _add_query(sq)

        sub_queries = assembled_queries
        if not sub_queries:
            return []

        # Optional Graph Retrieval Channel
        graph_candidates: List[Dict[str, Any]] = []
        target_entities = getattr(query_bundle, "target_entities", []) or []
        g_traversal_failed = False
        g_traversal_status = "not_executed"
        g_error = None

        if target_entities:
            try:
                try:
                    from .graph_search import GraphSearchEngine
                except (ImportError, ValueError):
                    from online.phase8_retrieval.graph_search import GraphSearchEngine
                ge = GraphSearchEngine()
                g_res = ge.search_graph(
                    tenant_id=tenant_id,
                    seed_entities=target_entities,
                    fetch_chunks=True,
                )
                _, g_chunks, _ = g_res
                g_traversal_failed = getattr(g_res, "failed", False)
                g_traversal_status = getattr(g_res, "status", "success" if g_chunks else "no_evidence_found")
                g_error = getattr(g_res, "error", None)

                for idx, gc in enumerate(g_chunks, start=1):
                    graph_candidates.append({
                        "chunk_id": gc.chunk_id,
                        "doc_id": gc.doc_id,
                        "tenant_id": tenant_id,
                        "version_id": getattr(gc, "version_id", None) or gc.metadata.get("version_id", "v1"),
                        "chunk_index": gc.chunk_index,
                        "page": gc.page,
                        "section": gc.section,
                        "text": gc.text,
                        "metadata": gc.metadata,
                        "graph_rank": idx,
                        "graph_score": gc.graph_score or 0.2,
                    })
            except Exception as ge_err:
                logger.debug(f"[RETRIEVER] Graph search optional channel failed: {ge_err}")
                g_traversal_failed = True
                g_traversal_status = "traversal_failed"
                g_error = str(ge_err)

        try:
            conn = self._get_connection(tenant_id=tenant_id)
        except Exception as db_conn_err:
            logger.error(f"[RETRIEVER] Failed to connect to PostgreSQL: {db_conn_err}")
            raise DatabaseUnavailableError(f"PostgreSQL database unavailable: {db_conn_err}") from db_conn_err

        try:
            subquery_results: List[List[HybridSearchResult]] = []
            subquery_stats: List[RetrievalStats] = []

            def _fetch_subquery(q_text: str):
                thread_conn = self._get_connection(tenant_id=tenant_id)
                try:
                    res_cands, res_stats = self.retrieve_single_query(
                        conn=thread_conn,
                        query_text=q_text,
                        tenant_id=tenant_id,
                        metadata_filters=filters,
                        graph_candidates=graph_candidates,
                        top_k=top_k,
                        rrf_k=rrf_k,
                    )
                    res_stats.graph_traversal_failed = g_traversal_failed
                    res_stats.graph_traversal_status = g_traversal_status
                    res_stats.graph_error = g_error
                    try:
                        thread_conn.commit()
                    except Exception:
                        pass
                    return res_cands, res_stats
                finally:
                    try:
                        self._release_connection(thread_conn)
                    except Exception:
                        pass

            if len(sub_queries) == 1:
                fused_candidates, stats = _fetch_subquery(sub_queries[0])
                subquery_results.append(fused_candidates)
                subquery_stats.append(stats)
            else:
                import concurrent.futures
                max_workers = min(len(sub_queries), 4)
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = [executor.submit(_fetch_subquery, q) for q in sub_queries]
                    for fut in concurrent.futures.as_completed(futures):
                        fused_candidates, stats = fut.result()
                        subquery_results.append(fused_candidates)
                        subquery_stats.append(stats)

            aggregated = CandidateList(aggregate_subquery_results(subquery_results, top_k=top_k))
            if subquery_stats:
                aggregated.retrieval_stats = aggregate_retrieval_stats(subquery_stats, len(aggregated))
            return aggregated
        except Exception as e:
            if isinstance(e, (psycopg2.OperationalError, psycopg2.DatabaseError)):
                raise DatabaseUnavailableError(f"Database query failed: {e}") from e
            raise
        finally:
            try:
                self._release_connection(conn)
            except Exception:
                pass

    async def async_retrieve_single_query(
        self,
        pool_or_conn: Any,
        query_text: str,
        tenant_id: str,
        metadata_filters: Optional[Dict[str, Any]] = None,
        graph_candidates: Optional[List[Dict[str, Any]]] = None,
        top_k: int = 20,
        rrf_k: int = 60,
    ) -> Tuple[List[HybridSearchResult], RetrievalStats]:
        """
        Executes multi-channel retrieval and RRF fusion asynchronously using asyncpg.
        """
        stats = RetrievalStats()
        t_start = time.perf_counter()

        active_filters = validate_metadata_filters(metadata_filters)
        active_filters["tenant_id"] = tenant_id

        # 1. Dense Vector Generation & Search
        dense_candidates = []
        query_vector = None
        try:
            t0 = time.perf_counter()
            query_vector = await asyncio.to_thread(
                get_query_embedding, query_text, self.config, self._gemini_client
            )
            stats.embedding_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            stats.dense_available = True
        except Exception as e_err:
            logger.warning(f"[RETRIEVER_ASYNC] Dense embedding failed/unavailable: {e_err}. Degraded to sparse-only.")
            err_cls = getattr(e_err, "error_class", type(e_err).__name__)
            query_vector = None
            stats.dense_available = False
            stats.embedding_latency_ms = 0.0
            stats.channel_degraded = True
            stats.channel_degraded_reason = f"Dense embedding unavailable: {err_cls}"
            stats.fallback_triggered = True
            stats.fallback_reason = f"Dense embedding unavailable: {err_cls}"

        # 2. Database Retrieval Channels
        t_db_start = time.perf_counter()
        sparse_candidates = []

        if hasattr(pool_or_conn, "acquire"):
            pool = pool_or_conn

            async def _run_dense(filt: Dict[str, Any]):
                if not stats.dense_available or query_vector is None:
                    return []
                try:
                    async with pool.acquire() as c:
                        return await async_execute_dense_search(
                            conn=c,
                            query_vector=query_vector,
                            tenant_id=tenant_id,
                            metadata_filters=filt,
                            limit=self.config.candidate_pool_size,
                            config=self.config,
                        )
                except Exception as d_err:
                    logger.warning(f"[RETRIEVER_ASYNC] Dense search failed: {d_err}")
                    stats.dense_available = False
                    stats.channel_degraded = True
                    stats.channel_degraded_reason = f"Dense search failed: {type(d_err).__name__}"
                    return []

            async def _run_sparse(filt: Dict[str, Any]):
                try:
                    async with pool.acquire() as c:
                        return await async_execute_sparse_search(
                            conn=c,
                            query_text=query_text,
                            tenant_id=tenant_id,
                            metadata_filters=filt,
                            limit=self.config.candidate_pool_size,
                            config=self.config,
                        )
                except Exception as s_err:
                    logger.warning(f"[RETRIEVER_ASYNC] Sparse search failed: {s_err}")
                    stats.sparse_available = False
                    stats.channel_degraded = True
                    stats.channel_degraded_reason = f"Sparse search failed: {type(s_err).__name__}"
                    return []

            t0_gather = time.perf_counter()
            dense_candidates, sparse_candidates = await asyncio.gather(
                _run_dense(active_filters), _run_sparse(active_filters)
            )
            stats.dense_latency_ms = round((time.perf_counter() - t0_gather) * 1000.0, 2) if stats.dense_available else 0.0
            stats.sparse_latency_ms = round((time.perf_counter() - t0_gather) * 1000.0, 2) if stats.sparse_available else 0.0
        else:
            conn = pool_or_conn
            if stats.dense_available and query_vector is not None:
                try:
                    t0 = time.perf_counter()
                    dense_candidates = await async_execute_dense_search(
                        conn=conn,
                        query_vector=query_vector,
                        tenant_id=tenant_id,
                        metadata_filters=active_filters,
                        limit=self.config.candidate_pool_size,
                        config=self.config,
                    )
                    stats.dense_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                except Exception as d_err:
                    logger.warning(f"[RETRIEVER_ASYNC] Dense search failed: {d_err}")
                    stats.dense_available = False
                    stats.channel_degraded = True
                    stats.channel_degraded_reason = f"Dense search failed: {type(d_err).__name__}"
                    dense_candidates = []
                    stats.dense_latency_ms = 0.0
            else:
                dense_candidates = []
                stats.dense_latency_ms = 0.0

            try:
                t0 = time.perf_counter()
                sparse_candidates = await async_execute_sparse_search(
                    conn=conn,
                    query_text=query_text,
                    tenant_id=tenant_id,
                    metadata_filters=active_filters,
                    limit=self.config.candidate_pool_size,
                    config=self.config,
                )
                stats.sparse_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                stats.sparse_available = True
            except Exception as s_err:
                logger.warning(f"[RETRIEVER_ASYNC] Sparse search failed: {s_err}")
                stats.sparse_available = False
                stats.channel_degraded = True
                stats.channel_degraded_reason = f"Sparse search failed: {type(s_err).__name__}"
                sparse_candidates = []
                stats.sparse_latency_ms = 0.0

        stats.initial_dense_candidates_count = len(dense_candidates)
        stats.dense_candidates_raw_count = len(dense_candidates)
        stats.dense_candidates_filtered_count = len(dense_candidates)
        stats.dense_candidates_count = len(dense_candidates)

        stats.initial_sparse_candidates_count = len(sparse_candidates)
        stats.sparse_candidates_raw_count = len(sparse_candidates)
        stats.sparse_candidates_filtered_count = len(sparse_candidates)
        stats.sparse_candidates_count = len(sparse_candidates)

        stats.initial_graph_candidates_count = len(graph_candidates) if graph_candidates else 0
        stats.graph_candidates_count = stats.initial_graph_candidates_count
        stats.graph_available = bool(graph_candidates)
        stats.metadata_filtered_candidates_count = (
            stats.initial_dense_candidates_count
            + stats.initial_sparse_candidates_count
            + stats.initial_graph_candidates_count
        )
        stats.db_total_latency_ms = round((time.perf_counter() - t_db_start) * 1000.0, 2)

        # Determine honest retrieval mode
        if stats.dense_available and stats.sparse_available:
            stats.retrieval_mode = "hybrid"
        elif stats.sparse_available:
            stats.retrieval_mode = "sparse_only"
        elif stats.dense_available:
            stats.retrieval_mode = "dense_only"
        else:
            stats.retrieval_mode = "failed"
        stats.retrieval_mode_before_fallback = stats.retrieval_mode

        # 3. Reciprocal Rank Fusion
        t0 = time.perf_counter()
        is_sparse_fallback = bool(sparse_candidates and all(c.get("is_fallback", False) for c in sparse_candidates))
        dense_w, sparse_w, graph_w = compute_adaptive_weights(
            query_text,
            base_dense=getattr(self.config, "dense_weight", 1.0),
            base_sparse=getattr(self.config, "sparse_weight", 1.0),
            base_graph=getattr(self.config, "graph_weight", 1.0),
            enable_adaptive=getattr(self.config, "enable_adaptive_weights", True),
            is_sparse_fallback=is_sparse_fallback,
        )
        if not stats.dense_available:
            dense_w = 0.0
        if not stats.sparse_available:
            sparse_w = 0.0
        if not stats.graph_available:
            graph_w = 0.0

        stats.dense_weight = dense_w
        stats.sparse_weight = sparse_w
        stats.graph_weight = graph_w

        fused = reciprocal_rank_fusion(
            dense_results=dense_candidates,
            sparse_results=sparse_candidates,
            graph_results=graph_candidates,
            top_k=top_k,
            rrf_k=rrf_k,
            dense_weight=dense_w,
            sparse_weight=sparse_w,
            graph_weight=graph_w,
        )

        # 4. Deliberate Fallback
        if (
            len(fused) < self.config.min_expected_candidates
            and has_optional_filters(active_filters)
            and self.config.filter_fallback_policy == "relax_metadata_keep_tenant"
        ):
            relaxed_filters = relax_optional_filters(active_filters)
            relaxed_filters["tenant_id"] = tenant_id

            stats.active_metadata_filters_before_fallback = dict(active_filters)
            stats.relaxed_metadata_filters_after_fallback = dict(relaxed_filters)

            if hasattr(pool_or_conn, "acquire"):
                fallback_dense, fallback_sparse = await asyncio.gather(
                    _run_dense(relaxed_filters), _run_sparse(relaxed_filters)
                )
            else:
                fallback_dense = []
                if stats.dense_available and query_vector is not None:
                    try:
                        fallback_dense = await async_execute_dense_search(
                            conn=pool_or_conn,
                            query_vector=query_vector,
                            tenant_id=tenant_id,
                            metadata_filters=relaxed_filters,
                            limit=self.config.candidate_pool_size,
                            config=self.config,
                        )
                    except Exception:
                        fallback_dense = []

                fallback_sparse = []
                if stats.sparse_available:
                    try:
                        fallback_sparse = await async_execute_sparse_search(
                            conn=pool_or_conn,
                            query_text=query_text,
                            tenant_id=tenant_id,
                            metadata_filters=relaxed_filters,
                            limit=self.config.candidate_pool_size,
                            config=self.config,
                        )
                    except Exception:
                        fallback_sparse = []

            stats.fallback_dense_candidates_count = len(fallback_dense)
            stats.fallback_sparse_candidates_count = len(fallback_sparse)
            stats.fallback_graph_candidates_count = 0

            # Update overall candidate counts to reflect total retrieved across initial + fallback
            stats.dense_candidates_count = stats.initial_dense_candidates_count + stats.fallback_dense_candidates_count
            stats.sparse_candidates_count = stats.initial_sparse_candidates_count + stats.fallback_sparse_candidates_count

            fallback_fused = reciprocal_rank_fusion(
                dense_results=fallback_dense,
                sparse_results=fallback_sparse,
                graph_results=graph_candidates,
                top_k=top_k,
                rrf_k=rrf_k,
                dense_weight=dense_w,
                sparse_weight=sparse_w,
                graph_weight=graph_w,
            )

            seen_keys = {(r.tenant_id, r.doc_id, str(getattr(r, "version_id", None) or "v1"), r.chunk_id) for r in fused}
            for fb_item in fallback_fused:
                key = (fb_item.tenant_id, fb_item.doc_id, str(getattr(fb_item, "version_id", None) or "v1"), fb_item.chunk_id)
                if key not in seen_keys:
                    fused.append(fb_item)
                    seen_keys.add(key)

            fused = fused[:top_k]
            stats.fallback_triggered = True
            stats.fallback_used = True
            stats.fallback_reason = "Relaxed metadata filters to avoid recall starvation; tenant isolation maintained."

        stats.fusion_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stats.fused_results_count = len(fused)
        stats.final_fused_candidates_count = len(fused)
        stats.hnsw_ef_search_used = max(self.config.hnsw_ef_search, self.config.candidate_pool_size * self.config.hnsw_overfetch_factor)
        stats.hnsw_iterative_scan_used = self.config.hnsw_iterative_scan
        stats.total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        return fused, stats


    async def async_retrieve(
        self,
        query_bundle: Any,
        top_k: int = 20,
        rrf_k: int = 60,
        pool: Optional[Any] = None,
    ) -> List[HybridSearchResult]:
        """
        Asynchronous retrieval accepting an OptimizedQueryBundle from Phase 7.
        Executes parallel dense/sparse search over the asyncpg connection pool.
        """
        if getattr(query_bundle, "is_short_circuit", lambda: False)():
            return []

        filters = getattr(query_bundle, "metadata_filters", None)
        if filters and hasattr(filters, "to_dict"):
            filters = filters.to_dict()

        tenant_id = getattr(query_bundle, "tenant_id", None)
        if not tenant_id and isinstance(filters, dict):
            tenant_id = filters.get("tenant_id")

        if not tenant_id or not str(tenant_id).strip():
            raise ValueError(
                "Multi-Tenant Isolation Error: 'tenant_id' is missing from query_bundle. "
                "Async retrieval cannot proceed without strict tenant isolation."
            )
        tenant_id = str(tenant_id).strip()

        # Extract queries: ALWAYS prioritize original_query first, rewrites are supplemental
        orig_q = getattr(query_bundle, "original_query", None) or getattr(query_bundle, "user_query", None) or ""
        rewritten_q = getattr(query_bundle, "rewritten_query", "") or ""
        raw_sub = getattr(query_bundle, "sub_queries", []) or getattr(query_bundle, "subqueries", []) or []

        assembled_queries: List[str] = []
        seen_norm_queries: Set[str] = set()

        def _add_query_async(q_str: Optional[str]):
            if not q_str or not str(q_str).strip():
                return
            cleaned = str(q_str).strip()
            norm = " ".join(cleaned.lower().split())
            if norm not in seen_norm_queries:
                seen_norm_queries.add(norm)
                assembled_queries.append(cleaned)

        _add_query_async(orig_q)
        _add_query_async(rewritten_q)
        for sq in raw_sub:
            _add_query_async(sq)

        sub_queries = assembled_queries
        if not sub_queries:
            return []

        # Optional Graph Retrieval Channel
        graph_candidates: List[Dict[str, Any]] = []
        target_entities = getattr(query_bundle, "target_entities", []) or []
        g_traversal_failed = False
        g_traversal_status = "not_executed"
        g_error = None

        if target_entities:
            try:
                try:
                    from .graph_search import GraphSearchEngine
                except (ImportError, ValueError):
                    from online.phase8_retrieval.graph_search import GraphSearchEngine
                ge = GraphSearchEngine()
                g_res = await asyncio.to_thread(
                    ge.search_graph,
                    tenant_id=tenant_id,
                    seed_entities=target_entities,
                    fetch_chunks=True,
                )
                _, g_chunks, _ = g_res
                g_traversal_failed = getattr(g_res, "failed", False)
                g_traversal_status = getattr(g_res, "status", "success" if g_chunks else "no_evidence_found")
                g_error = getattr(g_res, "error", None)

                for idx, gc in enumerate(g_chunks, start=1):
                    graph_candidates.append({
                        "chunk_id": gc.chunk_id,
                        "doc_id": gc.doc_id,
                        "tenant_id": tenant_id,
                        "version_id": getattr(gc, "version_id", None) or gc.metadata.get("version_id", "v1"),
                        "chunk_index": gc.chunk_index,
                        "page": gc.page,
                        "section": gc.section,
                        "text": gc.text,
                        "metadata": gc.metadata,
                        "graph_rank": idx,
                        "graph_score": gc.graph_score or 0.2,
                    })
            except Exception as ge_err:
                logger.debug(f"[RETRIEVER_ASYNC] Graph search optional channel failed: {ge_err}")
                g_traversal_failed = True
                g_traversal_status = "traversal_failed"
                g_error = str(ge_err)

        active_pool = pool
        if active_pool is None:
            try:
                from online.db.pool import get_db_pool
                active_pool = await get_db_pool()
            except Exception as e:
                logger.warning(f"[RETRIEVER] Could not obtain async DB pool: {e}. Falling back to sync retrieve.")
                return await asyncio.to_thread(self.retrieve, query_bundle, top_k, rrf_k)

        subquery_results: List[List[HybridSearchResult]] = []
        subquery_stats: List[RetrievalStats] = []
        for query_text in sub_queries:
            fused_candidates, stats = await self.async_retrieve_single_query(
                pool_or_conn=active_pool,
                query_text=query_text,
                tenant_id=tenant_id,
                metadata_filters=filters,
                graph_candidates=graph_candidates,
                top_k=top_k,
                rrf_k=rrf_k,
            )
            stats.graph_traversal_failed = g_traversal_failed
            stats.graph_traversal_status = g_traversal_status
            stats.graph_error = g_error
            subquery_results.append(fused_candidates)
            subquery_stats.append(stats)

        aggregated = CandidateList(aggregate_subquery_results(subquery_results, top_k=top_k))
        if subquery_stats:
            aggregated.retrieval_stats = aggregate_retrieval_stats(subquery_stats, len(aggregated))
        return aggregated



# Singleton default retriever instance
_default_retriever: Optional[HybridRetriever] = None


def get_default_retriever() -> HybridRetriever:
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = HybridRetriever()
    return _default_retriever


def retrieve(
    query_bundle: Any,
    top_k: int = 20,
    rrf_k: int = 60,
    config: Optional[RetrievalConfig] = None,
) -> List[HybridSearchResult]:
    """
    Public functional interface for Hybrid Retrieval.
    """
    retriever = HybridRetriever(config=config) if config is not None else get_default_retriever()
    return retriever.retrieve(
        query_bundle=query_bundle,
        top_k=top_k,
        rrf_k=rrf_k,
    )


async def async_retrieve(
    query_bundle: Any,
    top_k: int = 20,
    rrf_k: int = 60,
    pool: Optional[Any] = None,
    config: Optional[RetrievalConfig] = None,
) -> List[HybridSearchResult]:
    """
    Public asynchronous functional interface for Hybrid Retrieval using asyncpg pool.
    """
    retriever = HybridRetriever(config=config) if config is not None else get_default_retriever()
    return await retriever.async_retrieve(
        query_bundle=query_bundle,
        top_k=top_k,
        rrf_k=rrf_k,
        pool=pool,
    )
