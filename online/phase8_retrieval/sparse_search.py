"""
Sparse Lexical Search Module using PostgreSQL Full-Text Search (tsvector + ts_rank_cd).
Supports multilingual search (English, Nepali, mixed), acronyms, numbers, and exact identifiers.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

try:
    from .config import RetrievalConfig
    from .dense_search import build_filter_clause
except (ImportError, ValueError):
    from config import RetrievalConfig
    from dense_search import build_filter_clause

logger = logging.getLogger(__name__)

# Common English stopwords and conversational/question filler words to exclude from FTS
_STOPWORDS = {
    "a", "about", "above", "across", "after", "again", "against", "all", "am", "an", "and",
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
    "yourself", "yourselves", "compare", "compared", "comparison", "show", "list",
    "tell", "much", "many", "give", "find", "explain", "describe", "calculate",
    "per", "rate", "based", "according", "stated", "mentioned", "regarding"
}

_TEMPORAL_CORPUS_RE = re.compile(
    r'^(?:h[12]fy\d{2,4}|fy\d{2,4}|q[1-4]fy\d{2,4}|20\d{2}(?:/\d{2,4})?|\d{4}|nepal|nepals)$',
    re.IGNORECASE
)


def detect_fts_language(text: str, default_lang: str = "english") -> str:
    """
    Selects the PostgreSQL FTS configuration.
    If text contains non-ASCII characters (e.g. Devanagari / Nepali script),
    switches to 'simple' dictionary to prevent English stemmer from dropping words.
    """
    if not text:
        return default_lang

    # Check for non-ASCII characters (e.g. Nepali/Devanagari, Chinese, Arabic)
    has_non_ascii = any(ord(char) > 127 for char in text)
    if has_non_ascii or default_lang.lower() == "simple":
        return "simple"

    return default_lang.lower()


_TYPO_MAP = {
    "wht": "what",
    "percetnage": "percentage",
    "precentage": "percentage",
    "corect": "correct",
    "anser": "answer",
    "answr": "answer",
    "retreved": "retrieved",
    "retrived": "retrieved",
    "documnt": "document",
    "dokument": "document",
    "diference": "difference",
    "modle": "model",
    "triviaqa": ["triviaqa", "tqa"],
    "curatedtrec": ["curatedtrec", "ct"],
    "tqa": ["tqa", "triviaqa"],
    "ct": ["ct", "curatedtrec"],
    "webquestions": ["webquestions", "wq"],
    "wq": ["wq", "webquestions"],
    "naturalquestions": ["naturalquestions", "nq"],
    "nq": ["nq", "naturalquestions"],
}


def _categorize_query_terms(query_str: str, fts_lang: str = "english") -> Tuple[List[str], List[str], List[str]]:
    """
    Categorizes search terms into:
      1. content_tokens: domain/topical keywords (e.g. hydropower, capacity, agricultural, debt)
      2. temporal_corpus_tokens: high-frequency timeframe/country anchors (e.g. H1FY26, H1FY25, Nepal)
      3. all_tokens: cleaned sequence of all meaningful search terms
    Filters out conversational stopwords and strips tsquery syntax characters.
    """
    is_english = fts_lang == "english"
    raw_tokens = query_str.strip().split()
    punct_to_strip = " \t\n\r.,!?;:\"'()[]{}*|&!\\/`~#%^"

    content_tokens: List[str] = []
    temporal_corpus_tokens: List[str] = []
    all_tokens: List[str] = []
    seen = set()

    for raw_t in raw_tokens:
        t = raw_t.strip(punct_to_strip)
        t = re.sub(r'[&|!:()*\\\'"]', '', t)
        if not t or len(t) <= 1:
            continue

        low_t = t.lower()
        mapped = _TYPO_MAP.get(low_t)
        tokens_to_add = mapped if isinstance(mapped, (list, tuple)) else [mapped or low_t]

        for tok in tokens_to_add:
            if tok in seen:
                continue
            if is_english and tok in _STOPWORDS:
                continue
            seen.add(tok)
            all_tokens.append(tok)
            if _TEMPORAL_CORPUS_RE.match(tok):
                temporal_corpus_tokens.append(tok)
            else:
                content_tokens.append(tok)

    return content_tokens, temporal_corpus_tokens, all_tokens


def _build_controlled_tsquery(
    content_tokens: List[str],
    temporal_tokens: List[str],
    all_tokens: List[str],
    fts_lang: str = "english"
) -> Optional[str]:
    """
    Builds a controlled tsquery string for Strategy 2 fallback.
    Prevents high-frequency corpus/temporal tokens (Nepal, H1FY26) from dominating results
    by requiring at least one domain content token when content tokens are present.
    """
    if not all_tokens:
        return None

    if content_tokens:
        # Build content clause with prefix matching for words >= 4 chars
        c_parts = []
        for c in content_tokens:
            c_parts.append(c)
            if len(c) >= 4 and c.isalnum() and not c.isdigit():
                c_parts.append(f"{c}:*")
        content_clause = " | ".join(c_parts)

        if temporal_tokens:
            t_parts = []
            for t in temporal_tokens:
                t_parts.append(t)
                if len(t) >= 4 and t.isalnum() and not t.isdigit():
                    t_parts.append(f"{t}:*")
            temporal_clause = " | ".join(t_parts)
            # Require at least one content keyword AND at least one temporal/corpus token
            return f"({content_clause}) & ({temporal_clause})"
        else:
            return f"({content_clause})"

    # Fallback when only temporal/corpus tokens exist
    return " | ".join(all_tokens)


def _extract_tsquery_terms(query_str: str, fts_lang: str = "english") -> Optional[str]:
    """Backward compatibility wrapper delegating to _build_controlled_tsquery."""
    c_toks, t_toks, a_toks = _categorize_query_terms(query_str, fts_lang=fts_lang)
    return _build_controlled_tsquery(c_toks, t_toks, a_toks, fts_lang=fts_lang)


def execute_sparse_search(
    conn: Any,
    query_text: str,
    tenant_id: str,
    metadata_filters: Optional[Dict[str, Any]] = None,
    limit: int = 50,
    config: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """
    Executes a PostgreSQL Full-Text Search strictly scoped to tenant_id.
    Supports configurable FTS language and multilingual fallback.

    Returns:
        List of candidate dictionaries ordered by lexical rank score descending.
    """
    cleaned_query = query_text.strip()
    if not cleaned_query:
        return []

    default_lang = getattr(config, "fts_language", "english") if config else "english"
    fts_lang = detect_fts_language(cleaned_query, default_lang=default_lang)
    safe_lang = "simple" if fts_lang == "simple" else "english"

    content_tokens, temporal_tokens, all_tokens = _categorize_query_terms(cleaned_query, fts_lang=safe_lang)
    strategy1_query = " ".join(all_tokens) if all_tokens else cleaned_query

    params: Dict[str, Any] = {
        "tenant_id": tenant_id,
        "query_text": strategy1_query,
        "limit": limit,
    }

    filter_sql = build_filter_clause(metadata_filters, params)

    # Strategy 1: plainto_tsquery (AND matching within chosen FTS dictionary on cleaned tokens)
    sql_plain = f"""
        SELECT
            chunk_id,
            doc_id,
            chunk_index,
            page,
            section,
            text,
            metadata,
            ts_rank_cd(to_tsvector('{safe_lang}', text), plainto_tsquery('{safe_lang}', %(query_text)s)) AS rank_score
        FROM document_chunks
        WHERE tenant_id = %(tenant_id)s
          AND is_active = TRUE
          AND to_tsvector('{safe_lang}', text) @@ plainto_tsquery('{safe_lang}', %(query_text)s)
        {filter_sql}
        ORDER BY rank_score DESC
        LIMIT %(limit)s;
    """

    with conn.cursor() as cur:
        cur.execute(sql_plain, params)
        rows = cur.fetchall()

    row_fallback_map: Dict[Tuple[str, str], bool] = {(r[1], r[0]): False for r in rows}

    # Strategy 2: If fewer than 3 matches found, fall back to controlled tsquery expansion
    if len(rows) < 3:
        or_terms = _build_controlled_tsquery(content_tokens, temporal_tokens, all_tokens, fts_lang=safe_lang)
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
                    ts_rank_cd(to_tsvector('{safe_lang}', text), to_tsquery('{safe_lang}', %(or_terms)s)) AS rank_score
                FROM document_chunks
                WHERE tenant_id = %(tenant_id)s
                  AND is_active = TRUE
                  AND to_tsvector('{safe_lang}', text) @@ to_tsquery('{safe_lang}', %(or_terms)s)
                {filter_sql}
                ORDER BY rank_score DESC
                LIMIT %(limit)s;
            """
            with conn.cursor() as cur:
                try:
                    cur.execute(sql_or, params)
                    rows_or = cur.fetchall()

                    seen_keys = {(r[1], r[0]) for r in rows}
                    for r in rows_or:
                        key = (r[1], r[0])
                        if key not in seen_keys:
                            rows.append(r)
                            seen_keys.add(key)
                            row_fallback_map[key] = True
                    rows.sort(key=lambda x: x[7], reverse=True)
                    rows = rows[:limit]
                except Exception as e:
                    logger.debug(f"[SPARSE_SEARCH] Controlled fallback failed: {e}")
                    try:
                        conn.rollback()
                    except Exception:
                        pass

    results: List[Dict[str, Any]] = []
    for rank_idx, row in enumerate(rows, start=1):
        meta = row[6]
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                pass

        key = (row[1], row[0])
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
            "sparse_score": float(row[7]),
            "sparse_rank": rank_idx,
            "is_fallback": row_fallback_map.get(key, False),
        })

    return results


async def async_execute_sparse_search(
    conn: Any,
    query_text: str,
    tenant_id: str,
    metadata_filters: Optional[Dict[str, Any]] = None,
    limit: int = 50,
    config: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """
    Asynchronously executes full-text lexical search using asyncpg.
    Strictly scoped to tenant_id with parameterized filter clauses.
    """
    cleaned_query = query_text.strip()
    if not cleaned_query:
        return []

    default_lang = getattr(config, "fts_language", "english") if config else "english"
    fts_lang = detect_fts_language(cleaned_query, default_lang=default_lang)
    safe_lang = "simple" if fts_lang == "simple" else "english"

    content_tokens, temporal_tokens, all_tokens = _categorize_query_terms(cleaned_query, fts_lang=safe_lang)
    strategy1_query = " ".join(all_tokens) if all_tokens else cleaned_query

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

    sql_plain = f"""
        SELECT
            chunk_id,
            doc_id,
            chunk_index,
            page,
            section,
            text,
            metadata,
            ts_rank_cd(to_tsvector('{safe_lang}', text), plainto_tsquery('{safe_lang}', $1)) AS rank_score
        FROM document_chunks
        WHERE tenant_id = $2
          AND is_active = TRUE
          AND to_tsvector('{safe_lang}', text) @@ plainto_tsquery('{safe_lang}', $1)
        {filter_sql}
        ORDER BY rank_score DESC
        LIMIT ${limit_idx};
    """

    rows = await conn.fetch(sql_plain, strategy1_query, tenant_id, *filter_values, limit)
    row_fallback_map: Dict[Tuple[str, str], bool] = {(r["doc_id"], r["chunk_id"]): False for r in rows}

    if len(rows) < 3:
        or_terms = _build_controlled_tsquery(content_tokens, temporal_tokens, all_tokens, fts_lang=safe_lang)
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
                    ts_rank_cd(to_tsvector('{safe_lang}', text), to_tsquery('{safe_lang}', $1)) AS rank_score
                FROM document_chunks
                WHERE tenant_id = $2
                  AND is_active = TRUE
                  AND to_tsvector('{safe_lang}', text) @@ to_tsquery('{safe_lang}', $1)
                {filter_sql}
                ORDER BY rank_score DESC
                LIMIT ${limit_idx};
            """
            try:
                rows_or = await conn.fetch(sql_or, or_terms, tenant_id, *filter_values, limit)
                seen_keys = {(r["doc_id"], r["chunk_id"]) for r in rows}
                combined = list(rows)
                for r in rows_or:
                    key = (r["doc_id"], r["chunk_id"])
                    if key not in seen_keys:
                        combined.append(r)
                        seen_keys.add(key)
                        row_fallback_map[key] = True
                combined.sort(key=lambda x: x["rank_score"], reverse=True)
                rows = combined[:limit]
            except Exception as e:
                logger.debug(f"[SPARSE_SEARCH_ASYNC] Controlled fallback failed: {e}")

    results: List[Dict[str, Any]] = []
    for rank_idx, row in enumerate(rows, start=1):
        meta = row["metadata"]
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                pass

        key = (row["doc_id"], row["chunk_id"])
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
            "sparse_score": float(row["rank_score"]) if row["rank_score"] is not None else 0.0,
            "sparse_rank": rank_idx,
            "is_fallback": row_fallback_map.get(key, False),
        })

    return results
