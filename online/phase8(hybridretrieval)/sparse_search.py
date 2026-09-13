"""
Sparse Lexical Search Module using PostgreSQL Full-Text Search (tsvector + ts_rank_cd).

Matches exact keywords, table names, numbers, acronyms, and citations.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

try:
    from .dense_search import build_filter_clause
except (ImportError, ValueError):
    try:
        from dense_search import build_filter_clause
    except (ImportError, AttributeError):
        import importlib.util
        from pathlib import Path
        _ds_path = Path(__file__).resolve().parent / "dense_search.py"
        _spec = importlib.util.spec_from_file_location("_p8_dense_search", str(_ds_path))
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        build_filter_clause = _mod.build_filter_clause

logger = logging.getLogger(__name__)

# Common English stopwords to exclude when constructing fallback OR tsquery
_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves", "compare", "show", "list", "tell"
}


def _extract_tsquery_terms(query_str: str) -> Optional[str]:
    """Extracts non-stopword tokens and connects them with OR (|) for robust keyword matching."""
    tokens = re.findall(r"[a-zA-Z0-9_\-\.]+", query_str)
    meaningful = [t for t in tokens if t.lower() not in _STOPWORDS and len(t) > 1]
    if not meaningful:
        return None
    # Sanitize each token to alphanumeric
    clean_tokens = [re.sub(r"[^a-zA-Z0-9]", "", t) for t in meaningful]
    clean_tokens = [t for t in clean_tokens if t]
    if not clean_tokens:
        return None
    return " | ".join(clean_tokens)


def execute_sparse_search(
    conn: Any,
    query_text: str,
    tenant_id: str,
    metadata_filters: Optional[Dict[str, Any]] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """
    Executes a PostgreSQL Full-Text Search strictly scoped to tenant_id.
    Matches exact keywords, acronyms, and citations with ts_rank_cd scoring.

    Returns:
        List of candidate dictionaries ordered by lexical rank score descending,
        each containing 1-based sparse_rank and sparse_score.
    """
    cleaned_query = query_text.strip()
    if not cleaned_query:
        return []

    params: Dict[str, Any] = {
        "tenant_id": tenant_id,
        "query_text": cleaned_query,
        "limit": limit,
    }

    filter_sql = build_filter_clause(metadata_filters, params)

    # Strategy 1: Attempt plainto_tsquery (AND matching)
    sql_plain = f"""
        SELECT
            chunk_id,
            doc_id,
            chunk_index,
            page,
            section,
            text,
            metadata,
            ts_rank_cd(to_tsvector('english', text), plainto_tsquery('english', %(query_text)s)) AS rank_score
        FROM document_chunks
        WHERE tenant_id = %(tenant_id)s
          AND to_tsvector('english', text) @@ plainto_tsquery('english', %(query_text)s)
        {filter_sql}
        ORDER BY rank_score DESC
        LIMIT %(limit)s;
    """

    with conn.cursor() as cur:
        cur.execute(sql_plain, params)
        rows = cur.fetchall()

    # Strategy 2: If fewer than 3 matches found, fall back to OR keyword expansion
    if len(rows) < 3:
        or_terms = _extract_tsquery_terms(cleaned_query)
        if or_terms:
            params["or_terms"] = or_terms
            sql_or = f"""
                SELECT
                    chunk_id,
                    doc_id,
                    chunk_index,
                    page,
                    section,
                    text,
                    metadata,
                    ts_rank_cd(to_tsvector('english', text), to_tsquery('english', %(or_terms)s)) AS rank_score
                FROM document_chunks
                WHERE tenant_id = %(tenant_id)s
                  AND to_tsvector('english', text) @@ to_tsquery('english', %(or_terms)s)
                {filter_sql}
                ORDER BY rank_score DESC
                LIMIT %(limit)s;
            """
            with conn.cursor() as cur:
                cur.execute(sql_or, params)
                rows_or = cur.fetchall()
            
            # Combine without duplicating chunk_id
            seen_chunk_ids = {r[0] for r in rows}
            for r in rows_or:
                if r[0] not in seen_chunk_ids:
                    rows.append(r)
                    seen_chunk_ids.add(r[0])
            # Re-sort combined by score
            rows.sort(key=lambda x: x[7], reverse=True)
            rows = rows[:limit]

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
            "sparse_score": float(row[7]),
            "sparse_rank": rank_idx,
        })

    return results


async def async_execute_sparse_search(
    conn: Any,
    query_text: str,
    tenant_id: str,
    metadata_filters: Optional[Dict[str, Any]] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """
    Asynchronously executes full-text lexical search using asyncpg.
    Strictly scoped to tenant_id with parameterized filter clauses.
    """
    cleaned_query = query_text.strip()
    if not cleaned_query:
        return []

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

    sql_plain = f"""
        SELECT
            chunk_id,
            doc_id,
            chunk_index,
            page,
            section,
            text,
            metadata,
            ts_rank_cd(to_tsvector('english', text), plainto_tsquery('english', $1)) AS rank_score
        FROM document_chunks
        WHERE tenant_id = $2
          AND to_tsvector('english', text) @@ plainto_tsquery('english', $1)
        {filter_sql}
        ORDER BY rank_score DESC
        LIMIT ${limit_idx};
    """

    rows = await conn.fetch(sql_plain, cleaned_query, tenant_id, *filter_values, limit)

    if len(rows) < 3:
        or_terms = _extract_tsquery_terms(cleaned_query)
        if or_terms:
            sql_or = f"""
                SELECT
                    chunk_id,
                    doc_id,
                    chunk_index,
                    page,
                    section,
                    text,
                    metadata,
                    ts_rank_cd(to_tsvector('english', text), to_tsquery('english', $1)) AS rank_score
                FROM document_chunks
                WHERE tenant_id = $2
                  AND to_tsvector('english', text) @@ to_tsquery('english', $1)
                {filter_sql}
                ORDER BY rank_score DESC
                LIMIT ${limit_idx};
            """
            rows_or = await conn.fetch(sql_or, or_terms, tenant_id, *filter_values, limit)
            seen_chunk_ids = {r["chunk_id"] for r in rows}
            combined = list(rows)
            for r in rows_or:
                if r["chunk_id"] not in seen_chunk_ids:
                    combined.append(r)
                    seen_chunk_ids.add(r["chunk_id"])
            combined.sort(key=lambda x: x["rank_score"], reverse=True)
            rows = combined[:limit]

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
            "sparse_score": float(row["rank_score"]) if row["rank_score"] is not None else 0.0,
            "sparse_rank": rank_idx,
        })

    return results

