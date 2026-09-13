"""
Dense Semantic Vector Search Module using Gemini Embeddings and PostgreSQL pgvector (HNSW).
"""

import functools
import logging
import time
from typing import Any, Dict, List, Optional

import json
import numpy as np
from pgvector import Vector
from pgvector.psycopg2 import register_vector
import psycopg2

try:
    from .config import RetrievalConfig
except (ImportError, ValueError):
    try:
        from config import RetrievalConfig
    except (ImportError, AttributeError):
        import importlib.util
        from pathlib import Path
        _cfg_path = Path(__file__).resolve().parent / "config.py"
        _spec = importlib.util.spec_from_file_location("_p8_config", str(_cfg_path))
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        RetrievalConfig = _mod.RetrievalConfig

logger = logging.getLogger(__name__)

# Global LRU cache for query embeddings to eliminate redundant API calls
_EMBEDDING_CACHE: Dict[str, List[float]] = {}


def get_query_embedding(
    query_text: str,
    config: RetrievalConfig,
    client: Optional[Any] = None,
) -> List[float]:
    """
    Generates a 768-dimensional query embedding using Gemini's dual-encoder model.
    Caches results in memory for high-frequency or repeated sub-queries.
    """
    cleaned = query_text.strip()
    if cleaned in _EMBEDDING_CACHE:
        return _EMBEDDING_CACHE[cleaned]

    resolved_client = client
    if resolved_client is None:
        from google import genai
        api_key = config.gemini_api_key
        if not api_key:
            raise ValueError("GEMINI_API_KEY must be provided in environment or RetrievalConfig.")
        resolved_client = genai.Client(api_key=api_key)

    import time
    from google.genai import types

    last_err = None
    for attempt in range(1, 4):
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
            _EMBEDDING_CACHE[cleaned] = vector
            return vector
        except Exception as e:
            last_err = e
            time.sleep(1.0 * attempt)
            if client is None and config.gemini_api_key:
                from google import genai
                resolved_client = genai.Client(api_key=config.gemini_api_key)

    raise last_err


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
        params["filter_doc_id"] = metadata_filters["doc_id"]

    if "page" in metadata_filters and metadata_filters["page"] is not None:
        clauses.append("page = %(filter_page)s")
        params["filter_page"] = int(metadata_filters["page"])

    if "has_table" in metadata_filters and metadata_filters["has_table"] is not None:
        clauses.append("(metadata->>'has_table')::boolean = %(filter_has_table)s")
        params["filter_has_table"] = bool(metadata_filters["has_table"])

    if "section" in metadata_filters and metadata_filters["section"]:
        clauses.append("section ILIKE %(filter_section)s")
        params["filter_section"] = f"%{metadata_filters['section']}%"

    if clauses:
        return " AND " + " AND ".join(clauses)
    return ""


def execute_dense_search(
    conn: Any,
    query_vector: List[float],
    tenant_id: str,
    metadata_filters: Optional[Dict[str, Any]] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """
    Executes an HNSW-accelerated cosine distance search in PostgreSQL strictly scoped to tenant_id.

    Returns:
        List of candidate dictionaries ordered by cosine similarity descending,
        each containing 1-based dense_rank and dense_score.
    """
    register_vector(conn)
    vec_arr = np.array(query_vector, dtype=np.float32)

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
        {filter_sql}
        ORDER BY embedding <=> %(query_vector)s::vector ASC
        LIMIT %(limit)s;
    """

    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()

    results: List[Dict[str, Any]] = []
    for rank_idx, row in enumerate(rows, start=1):
        results.append({
            "chunk_id": row[0],
            "doc_id": row[1],
            "chunk_index": row[2],
            "page": row[3],
            "section": row[4],
            "text": row[5],
            "metadata": row[6],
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
) -> List[Dict[str, Any]]:
    """
    Asynchronously executes HNSW cosine distance vector search using asyncpg.
    Strictly scoped to tenant_id with parameterized filter clauses.
    """
    param_idx = 3
    filter_clauses = []
    filter_values = []

    if metadata_filters:
        if "doc_id" in metadata_filters and metadata_filters["doc_id"]:
            filter_clauses.append(f"doc_id = ${param_idx}")
            filter_values.append(metadata_filters["doc_id"])
            param_idx += 1

        if "page" in metadata_filters and metadata_filters["page"] is not None:
            filter_clauses.append(f"page = ${param_idx}")
            filter_values.append(int(metadata_filters["page"]))
            param_idx += 1

        if "has_table" in metadata_filters and metadata_filters["has_table"] is not None:
            filter_clauses.append(f"(metadata->>'has_table')::boolean = ${param_idx}")
            filter_values.append(bool(metadata_filters["has_table"]))
            param_idx += 1

        if "section" in metadata_filters and metadata_filters["section"]:
            filter_clauses.append(f"section ILIKE ${param_idx}")
            filter_values.append(f"%{metadata_filters['section']}%")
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
            "chunk_index": row["chunk_index"],
            "page": row["page"],
            "section": row["section"],
            "text": row["text"],
            "metadata": meta,
            "dense_score": float(row["similarity_score"]) if row["similarity_score"] is not None else 0.0,
            "dense_rank": rank_idx,
        })

    return results

