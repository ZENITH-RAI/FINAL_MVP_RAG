"""
Enterprise Hybrid Retrieval Engine.

Orchestrates Dual-Channel Search (Dense Semantic HNSW + Sparse Lexical tsvector)
and Reciprocal Rank Fusion (RRF) with Multi-Tenant Isolation and Multi-Subquery Aggregation.
"""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import psycopg2
from pgvector.psycopg2 import register_vector

try:
    from .config import RetrievalConfig
    from .dense_search import (
        async_execute_dense_search,
        execute_dense_search,
        get_query_embedding,
    )
    from .rrf import aggregate_subquery_results, compute_adaptive_weights, reciprocal_rank_fusion
    from .schemas import HybridSearchResult, RetrievalStats
    from .sparse_search import async_execute_sparse_search, execute_sparse_search
except (ImportError, ValueError):
    try:
        from config import RetrievalConfig
        from dense_search import (
            async_execute_dense_search,
            execute_dense_search,
            get_query_embedding,
        )
        from rrf import aggregate_subquery_results, compute_adaptive_weights, reciprocal_rank_fusion
        from schemas import HybridSearchResult, RetrievalStats
        from sparse_search import async_execute_sparse_search, execute_sparse_search
    except (ImportError, AttributeError):
        import importlib.util
        from pathlib import Path
        _p8_dir = Path(__file__).resolve().parent
        def _load_p8(name):
            _p = _p8_dir / f"{name}.py"
            _sp = importlib.util.spec_from_file_location(f"_p8_{name}", str(_p))
            _m = importlib.util.module_from_spec(_sp)
            _sp.loader.exec_module(_m)
            return _m

        _m_cfg = _load_p8("config")
        _m_sch = _load_p8("schemas")
        _m_ds = _load_p8("dense_search")
        _m_ss = _load_p8("sparse_search")
        _m_rrf = _load_p8("rrf")

        RetrievalConfig = _m_cfg.RetrievalConfig
        HybridSearchResult = _m_sch.HybridSearchResult
        RetrievalStats = _m_sch.RetrievalStats
        execute_dense_search = _m_ds.execute_dense_search
        async_execute_dense_search = getattr(_m_ds, "async_execute_dense_search", None)
        get_query_embedding = _m_ds.get_query_embedding
        execute_sparse_search = _m_ss.execute_sparse_search
        async_execute_sparse_search = getattr(_m_ss, "async_execute_sparse_search", None)
        reciprocal_rank_fusion = _m_rrf.reciprocal_rank_fusion
        compute_adaptive_weights = getattr(_m_rrf, "compute_adaptive_weights", lambda q: (1.0, 1.0))
        aggregate_subquery_results = _m_rrf.aggregate_subquery_results

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Production Hybrid Retrieval Engine for Multi-Tenant Enterprise RAG.
    """

    def __init__(self, config: Optional[RetrievalConfig] = None) -> None:
        self.config = config or RetrievalConfig()
        self._gemini_client = None
        self._init_gemini_client()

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

    def _get_connection(self):
        """Creates a PostgreSQL connection with pgvector registered."""
        conn = psycopg2.connect(**self.config.get_connection_kwargs())
        register_vector(conn)
        return conn

    def retrieve_single_query(
        self,
        conn: Any,
        query_text: str,
        tenant_id: str,
        metadata_filters: Optional[Dict[str, Any]] = None,
        top_k: int = 20,
        rrf_k: int = 60,
    ) -> Tuple[List[HybridSearchResult], RetrievalStats]:
        """
        Executes dual-channel retrieval and RRF fusion for an individual search string.
        """
        stats = RetrievalStats()
        t_start = time.perf_counter()

        # 1. Dense Vector Generation
        t0 = time.perf_counter()
        query_vector = get_query_embedding(query_text, self.config, client=self._gemini_client)
        stats.embedding_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 2. Database Retrieval Channels
        t_db_start = time.perf_counter()

        # Channel A: Dense Vector Search
        t0 = time.perf_counter()
        dense_candidates = execute_dense_search(
            conn=conn,
            query_vector=query_vector,
            tenant_id=tenant_id,
            metadata_filters=metadata_filters,
            limit=self.config.candidate_pool_size,
        )
        stats.dense_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stats.dense_candidates_count = len(dense_candidates)

        # Channel B: Sparse Lexical Search
        t0 = time.perf_counter()
        sparse_candidates = execute_sparse_search(
            conn=conn,
            query_text=query_text,
            tenant_id=tenant_id,
            metadata_filters=metadata_filters,
            limit=self.config.candidate_pool_size,
        )
        stats.sparse_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stats.sparse_candidates_count = len(sparse_candidates)

        stats.db_total_latency_ms = round((time.perf_counter() - t_db_start) * 1000.0, 2)

        # 3. Reciprocal Rank Fusion with Dynamic Adaptive Weights
        t0 = time.perf_counter()
        dense_w, sparse_w = compute_adaptive_weights(query_text)
        stats.dense_weight = dense_w
        stats.sparse_weight = sparse_w

        fused = reciprocal_rank_fusion(
            dense_results=dense_candidates,
            sparse_results=sparse_candidates,
            top_k=top_k,
            rrf_k=rrf_k,
            dense_weight=dense_w,
            sparse_weight=sparse_w,
        )
        stats.fusion_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stats.fused_results_count = len(fused)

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
        # 1. Short-Circuit Bypass: save 100% of retrieval cost and latency
        if getattr(query_bundle, "intent", None) in ("CHITCHAT", "OUT_OF_SCOPE"):
            logger.info(f"[RETRIEVER] Short-circuiting query with intent '{query_bundle.intent}'")
            return []

        # 2. Extract Tenant ID and Metadata Filters
        filters = getattr(query_bundle, "metadata_filters", {}) or {}
        tenant_id = filters.get("tenant_id")
        if not tenant_id:
            raise ValueError(
                "Multi-Tenant Isolation Error: 'tenant_id' is missing from metadata_filters. "
                "Retrieval cannot proceed without strict tenant isolation."
            )

        # 3. Determine Queries to Search (Multi-Subquery support)
        sub_queries = getattr(query_bundle, "sub_queries", []) or []
        if not sub_queries:
            sub_queries = [getattr(query_bundle, "rewritten_query", "")]
        sub_queries = [q.strip() for q in sub_queries if q and q.strip()]

        if not sub_queries:
            return []

        # 4. Execute Retrieval across Sub-Queries
        conn = self._get_connection()
        try:
            subquery_results: List[List[HybridSearchResult]] = []
            for query_text in sub_queries:
                fused_candidates, _ = self.retrieve_single_query(
                    conn=conn,
                    query_text=query_text,
                    tenant_id=tenant_id,
                    metadata_filters=filters,
                    top_k=top_k,
                    rrf_k=rrf_k,
                )
                subquery_results.append(fused_candidates)

            # 5. Aggregate Multi-Subquery Candidates
            return aggregate_subquery_results(subquery_results, top_k=top_k)

        finally:
            conn.close()

    async def async_retrieve_single_query(
        self,
        pool_or_conn: Any,
        query_text: str,
        tenant_id: str,
        metadata_filters: Optional[Dict[str, Any]] = None,
        top_k: int = 20,
        rrf_k: int = 60,
    ) -> Tuple[List[HybridSearchResult], RetrievalStats]:
        """
        Executes dual-channel retrieval and RRF fusion asynchronously using asyncpg.
        When provided an asyncpg.Pool, dense and sparse searches run concurrently via asyncio.gather.
        """
        stats = RetrievalStats()
        t_start = time.perf_counter()

        # 1. Dense Vector Generation
        t0 = time.perf_counter()
        query_vector = await asyncio.to_thread(
            get_query_embedding, query_text, self.config, self._gemini_client
        )
        stats.embedding_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 2. Database Retrieval Channels (Parallel Execution via Connection Pool)
        t_db_start = time.perf_counter()

        if hasattr(pool_or_conn, "acquire"):
            pool = pool_or_conn
            async def _run_dense():
                async with pool.acquire() as c:
                    return await async_execute_dense_search(
                        conn=c,
                        query_vector=query_vector,
                        tenant_id=tenant_id,
                        metadata_filters=metadata_filters,
                        limit=self.config.candidate_pool_size,
                    )

            async def _run_sparse():
                async with pool.acquire() as c:
                    return await async_execute_sparse_search(
                        conn=c,
                        query_text=query_text,
                        tenant_id=tenant_id,
                        metadata_filters=metadata_filters,
                        limit=self.config.candidate_pool_size,
                    )

            t0_gather = time.perf_counter()
            dense_candidates, sparse_candidates = await asyncio.gather(_run_dense(), _run_sparse())
            stats.dense_latency_ms = round((time.perf_counter() - t0_gather) * 1000.0, 2)
            stats.sparse_latency_ms = stats.dense_latency_ms
        else:
            conn = pool_or_conn
            t0 = time.perf_counter()
            dense_candidates = await async_execute_dense_search(
                conn=conn,
                query_vector=query_vector,
                tenant_id=tenant_id,
                metadata_filters=metadata_filters,
                limit=self.config.candidate_pool_size,
            )
            stats.dense_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            t0 = time.perf_counter()
            sparse_candidates = await async_execute_sparse_search(
                conn=conn,
                query_text=query_text,
                tenant_id=tenant_id,
                metadata_filters=metadata_filters,
                limit=self.config.candidate_pool_size,
            )
            stats.sparse_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        stats.dense_candidates_count = len(dense_candidates)
        stats.sparse_candidates_count = len(sparse_candidates)
        stats.db_total_latency_ms = round((time.perf_counter() - t_db_start) * 1000.0, 2)

        # 3. Reciprocal Rank Fusion with Dynamic Adaptive Weights
        t0 = time.perf_counter()
        dense_w, sparse_w = compute_adaptive_weights(query_text)
        stats.dense_weight = dense_w
        stats.sparse_weight = sparse_w

        fused = reciprocal_rank_fusion(
            dense_results=dense_candidates,
            sparse_results=sparse_candidates,
            top_k=top_k,
            rrf_k=rrf_k,
            dense_weight=dense_w,
            sparse_weight=sparse_w,
        )
        stats.fusion_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stats.fused_results_count = len(fused)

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

        tenant_id = getattr(query_bundle, "tenant_id", "nepal_ai_corp") or "nepal_ai_corp"
        filters = getattr(query_bundle, "metadata_filters", None)
        if filters and hasattr(filters, "to_dict"):
            filters = filters.to_dict()

        sub_queries = [getattr(query_bundle, "rewritten_query", str(query_bundle))]
        if hasattr(query_bundle, "subqueries") and query_bundle.subqueries:
            sub_queries.extend(query_bundle.subqueries)

        sub_queries = [q.strip() for q in sub_queries if q and q.strip()]
        if not sub_queries:
            return []

        active_pool = pool
        if active_pool is None:
            try:
                from online.db.pool import get_db_pool
                active_pool = await get_db_pool()
            except Exception as e:
                logger.warning(f"[RETRIEVER] Could not obtain async DB pool: {e}. Falling back to sync retrieve.")
                return await asyncio.to_thread(self.retrieve, query_bundle, top_k, rrf_k)

        subquery_results: List[List[HybridSearchResult]] = []
        for query_text in sub_queries:
            fused_candidates, _ = await self.async_retrieve_single_query(
                pool_or_conn=active_pool,
                query_text=query_text,
                tenant_id=tenant_id,
                metadata_filters=filters,
                top_k=top_k,
                rrf_k=rrf_k,
            )
            subquery_results.append(fused_candidates)

        return aggregate_subquery_results(subquery_results, top_k=top_k)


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

