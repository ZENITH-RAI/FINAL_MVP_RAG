"""
Dense Semantic Vector Search Module using Gemini Embeddings and PostgreSQL pgvector (HNSW).
Includes version-safe HNSW search breadth (ef_search) configuration and candidate overfetch.
"""

import functools
import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pgvector import Vector
from pgvector.psycopg2 import register_vector
import psycopg2

try:
    from .config import RetrievalConfig
except (ImportError, ValueError):
    from config import RetrievalConfig

from collections import OrderedDict
import threading

logger = logging.getLogger(__name__)


class EmbeddingGenerationError(RuntimeError):
    """Raised when Gemini embedding generation fails across all retry attempts."""
    def __init__(self, message: str, error_class: str = "EmbeddingGenerationError", retry_count: int = 0) -> None:
        super().__init__(message)
        self.error_class = error_class
        self.retry_count = retry_count


class QuotaExceededError(EmbeddingGenerationError):
    """Raised when provider daily or per-minute quota is exhausted."""
    pass


class RateLimitError(EmbeddingGenerationError):
    """Raised when provider request rate limit is hit."""
    pass


class ProviderTimeoutError(EmbeddingGenerationError):
    """Raised when provider connection or response times out."""
    pass


class AuthenticationError(EmbeddingGenerationError):
    """Raised when API credentials are missing or rejected."""
    pass


class DimensionMismatchError(ValueError):
    """Raised when generated embedding vector dimension differs from index dimension."""
    pass


def _sanitize_error_message(err: Exception) -> Tuple[str, str, Optional[float]]:
    """
    Sanitizes provider exceptions to prevent credential leakage while extracting
    exact error class and retry delay hints.
    """
    err_str = str(err)
    err_type = type(err).__name__

    # Strip any potential API key or authorization token patterns
    err_str = re.sub(r"AIza[0-9A-Za-z\-_]+", "[REDACTED_API_KEY]", err_str)
    err_str = re.sub(r"key=([^\s&]+)", "key=[REDACTED]", err_str)
    err_str = re.sub(r"Bearer\s+([^\s]+)", "Bearer [REDACTED]", err_str, flags=re.IGNORECASE)

    # Extract retry delay hint if present (e.g. "retry in 34.5s" or 'retryDelay': '34s')
    retry_delay_s = None
    delay_match = re.search(r"retry(?:\s+in)?\s+([0-9\.]+)\s*s", err_str, re.IGNORECASE)
    if not delay_match:
        delay_match = re.search(r"['\"]retryDelay['\"]\s*:\s*['\"]([0-9\.]+)s?['\"]", err_str)
    if delay_match:
        try:
            retry_delay_s = float(delay_match.group(1))
        except (ValueError, TypeError):
            pass

    # Classify error
    if "RESOURCE_EXHAUSTED" in err_str or "quota exceeded" in err_str.lower() or "429" in err_str:
        if "limit per day" in err_str.lower() or "daily" in err_str.lower():
            err_class = "QuotaExceededError"
        else:
            err_class = "RateLimitError"
    elif any(k in err_str for k in ["401", "403", "PERMISSION_DENIED", "UNAUTHENTICATED"]):
        err_class = "AuthenticationError"
    elif any(k in err_str for k in ["DeadlineExceeded", "TimeoutError", "timed out", "504"]):
        err_class = "ProviderTimeoutError"
    elif any(k in err_str for k in ["500", "502", "503", "UNAVAILABLE"]):
        err_class = "ProviderUnavailableError"
    else:
        err_class = err_type

    # Build safe summary message without raw internal payload
    safe_msg = f"{err_class}: {err_str[:200]}"
    return err_class, safe_msg, retry_delay_s


class ThreadSafeBoundedCache:
    """Thread-safe bounded LRU cache preventing unbounded memory growth and race conditions."""
    def __init__(self, maxsize: int = 500) -> None:
        self.maxsize = maxsize
        self._cache: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = value
            if len(self._cache) > self.maxsize:
                self._cache.popitem(last=False)

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._cache

    def __getitem__(self, key: str) -> Any:
        with self._lock:
            self._cache.move_to_end(key)
            return self._cache[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.put(key, value)

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


# Global thread-safe bounded LRU cache for query embeddings (max 500 entries)
_EMBEDDING_CACHE = ThreadSafeBoundedCache(maxsize=500)


def get_query_embedding(
    query_text: str,
    config: RetrievalConfig,
    client: Optional[Any] = None,
) -> List[float]:
    """
    Generates a query embedding using Gemini's dual-encoder model.
    Caches results in a bounded thread-safe LRU for high-frequency or repeated sub-queries.
    Enforces bounded retries, respects provider retryDelay hints, categorizes safe diagnostic
    telemetry, strictly validates dimensions, and never leaks credentials.
    """
    cleaned = query_text.strip()
    if not cleaned:
        raise ValueError("Cannot embed empty query text.")

    cached = _EMBEDDING_CACHE.get(cleaned)
    if cached is not None:
        return cached

    resolved_client = client
    if resolved_client is None:
        from google import genai
        api_key = config.gemini_api_key
        if not api_key:
            raise AuthenticationError("GEMINI_API_KEY must be provided in environment or RetrievalConfig.")
        resolved_client = genai.Client(api_key=api_key)

    import time
    from google.genai import types

    last_err_class = "EmbeddingGenerationError"
    last_safe_msg = ""
    retry_count = 0
    max_attempts = 3

    for attempt in range(1, max_attempts + 1):
        try:
            response = resolved_client.models.embed_content(
                model=config.embedding_model,
                contents=cleaned,
                config=types.EmbedContentConfig(
                    task_type=config.task_type,
                    output_dimensionality=config.embedding_dimension,
                ),
            )
            vector = list(response.embeddings[0].values)
            # Strict dimension verification: never mix incompatible dimensions in vector store
            if len(vector) != config.embedding_dimension:
                raise DimensionMismatchError(
                    f"Embedding dimension mismatch: expected {config.embedding_dimension}, "
                    f"got {len(vector)}. Incompatible vector dimensions cannot be queried in pgvector."
                )

            _EMBEDDING_CACHE[cleaned] = vector
            return vector

        except Exception as e:
            if isinstance(e, DimensionMismatchError):
                raise
            retry_count = attempt
            err_class, safe_msg, retry_hint = _sanitize_error_message(e)
            last_err_class = err_class
            last_safe_msg = safe_msg

            if attempt < max_attempts:
                # Use provider retry hint if small, otherwise bounded exponential backoff
                if retry_hint and 0.1 <= retry_hint <= 2.0:
                    backoff = retry_hint
                else:
                    backoff = min(0.4 * (2 ** (attempt - 1)), 1.5)
                time.sleep(backoff)
                if client is None and config.gemini_api_key:
                    from google import genai
                    resolved_client = genai.Client(api_key=config.gemini_api_key)

    # Instantiate specific typed error subclass preserving safe diagnostic telemetry
    if last_err_class == "QuotaExceededError":
        err_inst = QuotaExceededError(
            f"Embedding quota exhausted on model '{config.embedding_model}' after {retry_count} attempts: {last_safe_msg}",
            error_class="QuotaExceededError",
            retry_count=retry_count,
        )
    elif last_err_class == "RateLimitError":
        err_inst = RateLimitError(
            f"Embedding rate limit reached on model '{config.embedding_model}' after {retry_count} attempts: {last_safe_msg}",
            error_class="RateLimitError",
            retry_count=retry_count,
        )
    elif last_err_class == "ProviderTimeoutError":
        err_inst = ProviderTimeoutError(
            f"Embedding provider timed out after {retry_count} attempts: {last_safe_msg}",
            error_class="ProviderTimeoutError",
            retry_count=retry_count,
        )
    elif last_err_class == "AuthenticationError":
        err_inst = AuthenticationError(
            f"Embedding provider authentication failed: {last_safe_msg}",
            error_class="AuthenticationError",
            retry_count=retry_count,
        )
    else:
        err_inst = EmbeddingGenerationError(
            f"Embedding generation failed ({last_err_class}) after {retry_count} attempts: {last_safe_msg}",
            error_class=last_err_class,
            retry_count=retry_count,
        )

    logger.warning(f"[DENSE_EMBEDDING] {err_inst}")
    raise err_inst


def probe_dense_embedding_readiness(config: Optional[RetrievalConfig] = None) -> Dict[str, Any]:
    """
    Startup and readiness check that tests configured embedding provider availability
    before accepting production traffic. Never exposes API keys.
    """
    cfg = config or RetrievalConfig()
    probe_text = "readiness check"
    t0 = time.perf_counter()
    try:
        vec = get_query_embedding(probe_text, cfg)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "status": "ready",
            "provider": "gemini",
            "model": cfg.embedding_model,
            "dimension": len(vec),
            "expected_dimension": cfg.embedding_dimension,
            "dimension_valid": len(vec) == cfg.embedding_dimension,
            "latency_ms": latency_ms,
        }
    except Exception as e:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        err_class, safe_msg, _ = _sanitize_error_message(e)
        return {
            "status": "unavailable",
            "provider": "gemini",
            "model": cfg.embedding_model,
            "expected_dimension": cfg.embedding_dimension,
            "dimension_valid": False,
            "error_class": err_class,
            "degradation_reason": safe_msg,
            "fallback_strategy": getattr(cfg, "embedding_fallback_strategy", "sparse_only"),
            "latency_ms": latency_ms,
        }



def build_filter_clause(
    metadata_filters: Optional[Dict[str, Any]],
    params: Dict[str, Any],
) -> str:
    """
    Constructs parameterized SQL WHERE conditions for document metadata.
    Prevents SQL injection by strictly using parameter mapping.
    """
    clauses = []
    if not metadata_filters:
        return ""

    if "doc_id" in metadata_filters and metadata_filters["doc_id"]:
        clauses.append("doc_id = %(filter_doc_id)s")
        params["filter_doc_id"] = str(metadata_filters["doc_id"]).strip()

    if "page" in metadata_filters and metadata_filters["page"] is not None:
        try:
            clauses.append("page = %(filter_page)s")
            params["filter_page"] = int(metadata_filters["page"])
        except (ValueError, TypeError):
            pass

    if "has_table" in metadata_filters and metadata_filters["has_table"] is True:
        clauses.append("(metadata->>'has_table')::boolean = TRUE")

    if "section" in metadata_filters and metadata_filters["section"]:
        clauses.append("section ILIKE %(filter_section)s")
        params["filter_section"] = f"%{str(metadata_filters['section']).strip()}%"

    if clauses:
        return " AND " + " AND ".join(clauses)
    return ""


def configure_hnsw_session(
    cur: Any,
    ef_search: int,
    iterative_scan_mode: str = "auto",
) -> Dict[str, Any]:
    """
    Sets version-compatible HNSW search breadth on the current connection cursor.
    Safely probes for pgvector 0.8.0+ iterative_scan before setting to avoid crashing on older versions.
    """
    telemetry: Dict[str, Any] = {"ef_search": ef_search, "iterative_scan": None}

    # 1. Set ef_search (universally supported in pgvector 0.5.0+)
    try:
        cur.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)};")
    except Exception as exc:
        logger.debug(f"[HNSW_CONFIG] Could not set hnsw.ef_search: {exc}")

    # 2. Safely probe for iterative_scan parameter
    if iterative_scan_mode in ("relaxed", "strict", "auto", "relaxed_order", "strict_order", "off"):
        try:
            cur.execute("SELECT 1 FROM pg_settings WHERE name = 'hnsw.iterative_scan';")
            if cur.fetchone():
                if iterative_scan_mode in ("relaxed", "auto", "relaxed_order"):
                    scan_val = "relaxed_order"
                elif iterative_scan_mode in ("strict", "strict_order"):
                    scan_val = "strict_order"
                else:
                    scan_val = "off"
                cur.execute(f"SET LOCAL hnsw.iterative_scan = '{scan_val}';")
                telemetry["iterative_scan"] = scan_val
        except Exception as exc:
            try:
                cur.connection.rollback()
            except Exception:
                pass
            logger.debug(f"[HNSW_CONFIG] Could not probe or set hnsw.iterative_scan: {exc}")

    return telemetry


async def async_configure_hnsw_session(
    conn: Any,
    ef_search: int,
    iterative_scan_mode: str = "auto",
) -> Dict[str, Any]:
    """
    Asynchronously sets version-compatible HNSW search parameters using asyncpg.
    """
    telemetry: Dict[str, Any] = {"ef_search": ef_search, "iterative_scan": None}

    try:
        await conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)};")
    except Exception as exc:
        logger.debug(f"[HNSW_CONFIG_ASYNC] Could not set hnsw.ef_search: {exc}")

    if iterative_scan_mode in ("relaxed", "strict", "auto", "relaxed_order", "strict_order", "off"):
        try:
            row = await conn.fetchrow("SELECT 1 FROM pg_settings WHERE name = 'hnsw.iterative_scan';")
            if row:
                if iterative_scan_mode in ("relaxed", "auto", "relaxed_order"):
                    scan_val = "relaxed_order"
                elif iterative_scan_mode in ("strict", "strict_order"):
                    scan_val = "strict_order"
                else:
                    scan_val = "off"
                await conn.execute(f"SET LOCAL hnsw.iterative_scan = '{scan_val}';")
                telemetry["iterative_scan"] = scan_val
        except Exception as exc:
            logger.debug(f"[HNSW_CONFIG_ASYNC] Could not probe or set hnsw.iterative_scan: {exc}")

    return telemetry


def execute_dense_search(
    conn: Any,
    query_vector: List[float],
    tenant_id: str,
    metadata_filters: Optional[Dict[str, Any]] = None,
    limit: int = 50,
    config: Optional[RetrievalConfig] = None,
) -> List[Dict[str, Any]]:
    """
    Executes an HNSW-accelerated cosine distance search in PostgreSQL strictly scoped to tenant_id.
    Expands ef_search dynamically to prevent candidate starvation when filters are applied.

    Returns:
        List of candidate dictionaries ordered by cosine similarity descending,
        each containing 1-based dense_rank and dense_score.
    """
    try:
        register_vector(conn)
    except Exception:
        pass
    vec_arr = np.array(query_vector, dtype=np.float32)

    cfg = config or RetrievalConfig()
    expected_dim = getattr(cfg, "embedding_dimension", 768)
    if len(query_vector) != expected_dim:
        raise DimensionMismatchError(
            f"Query vector dimension mismatch: expected {expected_dim}, got {len(query_vector)}. "
            f"Never mix incompatible vector dimensions in pgvector index."
        )

    overfetch_factor = getattr(cfg, "hnsw_overfetch_factor", 2)
    base_ef = getattr(cfg, "hnsw_ef_search", 120)
    iterative_scan = getattr(cfg, "hnsw_iterative_scan", "auto")

    # Expand ef_search when filters are active to prevent ANN graph starvation
    has_extra_filters = bool(metadata_filters and any(k != "tenant_id" for k in metadata_filters))
    effective_ef = max(base_ef, limit * (overfetch_factor + (1 if has_extra_filters else 0)))

    params: Dict[str, Any] = {
        "tenant_id": tenant_id,
        "query_vector": vec_arr,
        "limit": limit,
    }

    filter_sql = build_filter_clause(metadata_filters, params)

    sql = f"""
        SELECT
            chunk_id,
            doc_id,
            chunk_index,
            page,
            section,
            text,
            metadata,
            1 - (embedding <=> %(query_vector)s::vector) AS similarity_score
        FROM document_chunks
        WHERE tenant_id = %(tenant_id)s
          AND is_active = TRUE
        {filter_sql}
        ORDER BY embedding <=> %(query_vector)s::vector ASC
        LIMIT %(limit)s;
    """

    with conn.cursor() as cur:
        configure_hnsw_session(cur, ef_search=effective_ef, iterative_scan_mode=iterative_scan)
        cur.execute(sql, params)
        rows = cur.fetchall()

    results: List[Dict[str, Any]] = []
    for rank_idx, row in enumerate(rows, start=1):
        meta = row[6]
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                pass

        results.append({
            "chunk_id": row[0],
            "doc_id": row[1],
            "version_id": (meta.get("version_id") if isinstance(meta, dict) else None) or "v1",
            "tenant_id": tenant_id,
            "chunk_index": row[2],
            "page": row[3],
            "section": row[4],
            "text": row[5],
            "metadata": meta or {},
            "dense_score": float(row[7]),
            "dense_rank": rank_idx,
        })

    return results


async def async_execute_dense_search(
    conn: Any,
    query_vector: List[float],
    tenant_id: str,
    metadata_filters: Optional[Dict[str, Any]] = None,
    limit: int = 50,
    config: Optional[RetrievalConfig] = None,
) -> List[Dict[str, Any]]:
    """
    Asynchronously executes HNSW cosine distance vector search using asyncpg.
    Strictly scoped to tenant_id with parameterized filter clauses and expanded ef_search.
    """
    cfg = config or RetrievalConfig()
    expected_dim = getattr(cfg, "embedding_dimension", 768)
    if len(query_vector) != expected_dim:
        raise DimensionMismatchError(
            f"Query vector dimension mismatch: expected {expected_dim}, got {len(query_vector)}. "
            f"Never mix incompatible vector dimensions in pgvector index."
        )

    overfetch_factor = getattr(cfg, "hnsw_overfetch_factor", 2)
    base_ef = getattr(cfg, "hnsw_ef_search", 120)
    iterative_scan = getattr(cfg, "hnsw_iterative_scan", "auto")

    has_extra_filters = bool(metadata_filters and any(k != "tenant_id" for k in metadata_filters))
    effective_ef = max(base_ef, limit * (overfetch_factor + (1 if has_extra_filters else 0)))

    await async_configure_hnsw_session(conn, ef_search=effective_ef, iterative_scan_mode=iterative_scan)

    param_idx = 3
    filter_clauses = []
    filter_values = []

    if metadata_filters:
        if "doc_id" in metadata_filters and metadata_filters["doc_id"]:
            filter_clauses.append(f"doc_id = ${param_idx}")
            filter_values.append(str(metadata_filters["doc_id"]).strip())
            param_idx += 1

        if "page" in metadata_filters and metadata_filters["page"] is not None:
            try:
                filter_clauses.append(f"page = ${param_idx}")
                filter_values.append(int(metadata_filters["page"]))
                param_idx += 1
            except (ValueError, TypeError):
                pass

        if "has_table" in metadata_filters and metadata_filters["has_table"] is not None:
            filter_clauses.append(f"(metadata->>'has_table')::boolean = ${param_idx}")
            filter_values.append(bool(metadata_filters["has_table"]))
            param_idx += 1

        if "section" in metadata_filters and metadata_filters["section"]:
            filter_clauses.append(f"section ILIKE ${param_idx}")
            filter_values.append(f"%{str(metadata_filters['section']).strip()}%")
            param_idx += 1

    filter_sql = (" AND " + " AND ".join(filter_clauses)) if filter_clauses else ""
    limit_idx = param_idx

    sql = f"""
        SELECT
            chunk_id,
            doc_id,
            chunk_index,
            page,
            section,
            text,
            metadata,
            1.0 - (embedding <=> $1) AS similarity_score
        FROM document_chunks
        WHERE tenant_id = $2
          AND is_active = TRUE
        {filter_sql}
        ORDER BY embedding <=> $1 ASC
        LIMIT ${limit_idx};
    """

    vec = Vector(query_vector) if not isinstance(query_vector, Vector) else query_vector
    rows = await conn.fetch(sql, vec, tenant_id, *filter_values, limit)

    results: List[Dict[str, Any]] = []
    for rank_idx, row in enumerate(rows, start=1):
        meta = row["metadata"]
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                pass

        results.append({
            "chunk_id": row["chunk_id"],
            "doc_id": row["doc_id"],
            "version_id": (meta.get("version_id") if isinstance(meta, dict) else None) or "v1",
            "tenant_id": tenant_id,
            "chunk_index": row["chunk_index"],
            "page": row["page"],
            "section": row["section"],
            "text": row["text"],
            "metadata": meta or {},
            "dense_score": float(row["similarity_score"]) if row["similarity_score"] is not None else 0.0,
            "dense_rank": rank_idx,
        })

    return results
