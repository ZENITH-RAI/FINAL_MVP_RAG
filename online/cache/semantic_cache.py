"""
High-Performance PostgreSQL + pgvector Semantic Query Cache Engine (Phase 6.9 Gate).

Intercepts repetitive and semantically equivalent queries prior to executing
the multi-stage online pipeline (Phases 7 through 10).
Features:
- Tenant isolation and strict corpus version scoping.
- Prompt and embedding model version awareness.
- Uniqueness and upsert semantics (no unbounded duplicate row growth).
- Citation freshness verification (never serves answers citing superseded/deleted chunks).
- Expiry cleanup and tenant corpus invalidation.
"""

import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import psycopg2
from pgvector.psycopg2 import register_vector

try:
    from .config import SemanticCacheConfig
except (ImportError, ValueError):
    from config import SemanticCacheConfig

from collections import OrderedDict
import threading

logger = logging.getLogger("online.cache.semantic_cache")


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


# Fast in-process bounded thread-safe LRU cache for query embeddings
_LOCAL_EMBED_CACHE = ThreadSafeBoundedCache(maxsize=500)



def normalize_query_text(text: str) -> str:
    """Normalizes query by lowercasing, stripping punctuation, and collapsing whitespace."""
    t = text.lower().strip()
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


class SemanticCacheManager:
    """
    Manages Tier 1 (Exact Match) and Tier 2 (Vector Semantic Similarity) query caching
    stored natively in PostgreSQL using pgvector HNSW indexing.
    """

    def __init__(self, config: Optional[SemanticCacheConfig] = None) -> None:
        self.config = config or SemanticCacheConfig.from_env()
        self._genai_client = None

    def _get_connection(self, tenant_id: Optional[str] = None, is_platform_admin: bool = False):
        """Creates a PostgreSQL connection, registers vector handler, and sets RLS session parameters."""
        conn = psycopg2.connect(
            host=self.config.db_host,
            port=self.config.db_port,
            user=self.config.db_user,
            password=self.config.db_password,
            dbname=self.config.db_name,
        )
        register_vector(conn)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT set_config('app.current_tenant', %s, false), "
                    "set_config('app.is_platform_admin', %s, false), "
                    "set_config('app.is_admin', %s, false);",
                    (
                        str(tenant_id).strip() if tenant_id else "",
                        "true" if is_platform_admin else "false",
                        "true" if is_platform_admin else "false",
                    ),
                )
        except Exception as e:
            logger.warning(f"[SEMANTIC_CACHE] Failed to set tenant RLS context: {e}")
        return conn

    def init_db(self, schema_path: Optional[Path] = None) -> None:
        """Executes versioned migrations or cache_schema.sql to create tables and indexes idempotently."""
        with self._get_connection() as conn:
            if schema_path is not None:
                if not schema_path.exists():
                    raise FileNotFoundError(f"Cache schema not found at {schema_path}")
                with open(schema_path, "r", encoding="utf-8") as f:
                    sql = f.read()
                with conn.cursor() as cur:
                    cur.execute(sql)
                conn.commit()
                logger.info(f"Initialized query_cache from {schema_path}.")
            else:
                try:
                    from migrations.runner import apply_migrations
                    applied = apply_migrations(conn)
                    if applied:
                        logger.info(f"Initialized query_cache via migrations: {applied}")
                    else:
                        logger.info("query_cache schema is up to date.")
                except Exception as mig_err:
                    logger.warning(f"Migration runner fallback ({mig_err}), executing cache_schema.sql directly...")
                    target = Path(__file__).resolve().parent / "cache_schema.sql"
                    if target.exists():
                        with open(target, "r", encoding="utf-8") as f:
                            sql = f.read()
                        with conn.cursor() as cur:
                            cur.execute(sql)
                        conn.commit()
                        logger.info("Initialized PostgreSQL query_cache schema successfully.")

    def _get_embedding(self, query: str) -> List[float]:
        """Generates or retrieves cached 768d query embedding via Google Gemini."""
        norm = normalize_query_text(query)
        if norm in _LOCAL_EMBED_CACHE:
            return _LOCAL_EMBED_CACHE[norm]

        if self._genai_client is None:
            from google import genai
            api_key = self.config.gemini_api_key
            if not api_key:
                raise ValueError("GEMINI_API_KEY must be provided for semantic cache embeddings.")
            self._genai_client = genai.Client(api_key=api_key)

        from google.genai import types

        response = self._genai_client.models.embed_content(
            model=self.config.embedding_model,
            contents=query.strip(),
            config=types.EmbedContentConfig(
                task_type=self.config.task_type,
                output_dimensionality=self.config.embedding_dimension,
            ),
        )
        if hasattr(response, "embeddings") and response.embeddings:
            vec = list(response.embeddings[0].values)
        elif hasattr(response, "embedding"):
            vec = list(response.embedding.values)
        else:
            vec = list(response[0].values)
        _LOCAL_EMBED_CACHE[norm] = vec
        return vec

    def get_tenant_corpus_version(self, tenant_id: str, conn: Optional[Any] = None) -> str:
        """
        Fetches the current active corpus fingerprint for a tenant.
        Falls back to 'initial' if table or state does not yet exist.
        """
        own_conn = False
        if conn is None:
            conn = self._get_connection(tenant_id=tenant_id)
            own_conn = True
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT corpus_version FROM tenant_corpus_state WHERE tenant_id = %s;
                    """,
                    (tenant_id,),
                )
                row = cur.fetchone()
                if row and row[0]:
                    return row[0]

                # Fallback: check document_versions
                cur.execute(
                    """
                    SELECT doc_id, version_id FROM document_versions 
                    WHERE tenant_id = %s AND state = 'active';
                    """,
                    (tenant_id,),
                )
                pairs = cur.fetchall()
                if pairs:
                    import hashlib
                    s = ";".join(f"{p[0]}:{p[1]}" for p in sorted(pairs))
                    return f"corpus_{hashlib.sha256(s.encode('utf-8')).hexdigest()[:16]}"
                return "initial"
        except Exception:
            return "initial"
        finally:
            if own_conn:
                conn.close()

    def verify_citations_freshness(
        self,
        cur: Any,
        tenant_id: str,
        bundle_dict: Dict[str, Any],
    ) -> bool:
        """
        Verifies that all citations / evidence cited in bundle_dict point to active,
        non-superseded document versions and active chunks in document_chunks.
        Returns False if any cited chunk or document version has been superseded or deleted.
        """
        citations = (
            bundle_dict.get("citations")
            or bundle_dict.get("verified_citations")
            or bundle_dict.get("evidence_items")
            or []
        )
        if not citations:
            return True

        for cit in citations:
            if not isinstance(cit, dict):
                continue
            doc_id = cit.get("doc_id")
            chunk_id = cit.get("chunk_id")
            version_id = cit.get("version_id")

            # Skip virtual / KG citations
            if not doc_id or doc_id == "knowledge_graph":
                continue

            # 1. Check document version state
            if version_id:
                cur.execute(
                    """
                    SELECT state FROM document_versions
                    WHERE tenant_id = %s AND doc_id = %s AND version_id = %s;
                    """,
                    (tenant_id, doc_id, version_id),
                )
                ver_row = cur.fetchone()
                if not ver_row or ver_row[0] != "active":
                    logger.info(
                        f"[CACHE STALE] Cited doc_id='{doc_id}' version='{version_id}' is no longer active (state={ver_row[0] if ver_row else 'deleted'})."
                    )
                    return False

            # 2. Check chunk active status
            if chunk_id:
                cur.execute(
                    """
                    SELECT is_active FROM document_chunks
                    WHERE tenant_id = %s AND doc_id = %s AND chunk_id = %s;
                    """,
                    (tenant_id, doc_id, chunk_id),
                )
                chunk_row = cur.fetchone()
                if not chunk_row or not chunk_row[0]:
                    logger.info(
                        f"[CACHE STALE] Cited chunk_id='{chunk_id}' (doc_id='{doc_id}') is inactive or deleted."
                    )
                    return False

        return True

    def lookup(
        self,
        query: str,
        tenant_id: str,
        corpus_version: Optional[str] = None,
        prompt_version: str = "v1",
        embedding_model: Optional[str] = None,
        similarity_threshold: Optional[float] = None,
        bypass_cache: bool = False,
    ) -> Optional[Tuple[Dict[str, Any], str, float]]:
        """
        Executes two-tier cache lookup strictly scoped to:
          - tenant_id
          - corpus_version (bypasses entries when tenant corpus changes)
          - prompt_version (bypasses entries when system prompt changes)
          - embedding_model (bypasses entries when embedding model changes)

        Also verifies evidence citation freshness before serving.

        Returns:
          (response_bundle_dict, hit_type ("exact" or "semantic"), similarity_score)
          or None on cache miss / stale invalidation / bypass.
        """
        if not self.config.enabled or bypass_cache:
            return None

        norm_query = normalize_query_text(query)
        threshold = similarity_threshold or self.config.similarity_threshold
        target_model = embedding_model or self.config.embedding_model

        try:
            with self._get_connection(tenant_id=tenant_id) as conn:
                target_corpus_ver = corpus_version or self.get_tenant_corpus_version(tenant_id, conn)

                with conn.cursor() as cur:
                    # -------------------------------------------------------------
                    # TIER 1: EXACT MATCH LOOKUP
                    # -------------------------------------------------------------
                    cur.execute(
                        """
                        SELECT id, response_bundle
                        FROM query_cache
                        WHERE tenant_id = %s 
                          AND corpus_version = %s
                          AND prompt_version = %s
                          AND embedding_model = %s
                          AND normalized_query = %s 
                          AND expires_at > CURRENT_TIMESTAMP
                        ORDER BY created_at DESC
                        LIMIT 1;
                        """,
                        (tenant_id, target_corpus_ver, prompt_version, target_model, norm_query),
                    )
                    row = cur.fetchone()
                    if row:
                        cache_id, bundle_data = row[0], row[1]
                        bundle_dict = bundle_data if isinstance(bundle_data, dict) else json.loads(bundle_data)

                        # Verify citation freshness
                        if not self.verify_citations_freshness(cur, tenant_id, bundle_dict):
                            # Purge stale cache entry
                            cur.execute("DELETE FROM query_cache WHERE id = %s;", (cache_id,))
                            conn.commit()
                            logger.info(f"[CACHE PURGE: STALE CITATIONS] Query='{query[:40]}'")
                            return None

                        cur.execute(
                            """
                            UPDATE query_cache
                            SET hit_count = hit_count + 1, last_hit_at = CURRENT_TIMESTAMP
                            WHERE id = %s;
                            """,
                            (cache_id,),
                        )
                        conn.commit()
                        logger.info(f"[CACHE HIT: EXACT] Query='{query[:40]}' (Tenant: {tenant_id}, Corpus: {target_corpus_ver})")
                        return (bundle_dict, "exact", 1.0)

                    # -------------------------------------------------------------
                    # TIER 2: VECTOR SEMANTIC LOOKUP
                    # -------------------------------------------------------------
                    import numpy as np
                    query_vec = self._get_embedding(query)
                    vec_arr = np.array(query_vec, dtype=np.float32)
                    cur.execute(
                        """
                        SELECT id, response_bundle, (1 - (query_embedding <=> %s::vector)) AS similarity
                        FROM query_cache
                        WHERE tenant_id = %s 
                          AND corpus_version = %s
                          AND prompt_version = %s
                          AND embedding_model = %s
                          AND expires_at > CURRENT_TIMESTAMP
                        ORDER BY query_embedding <=> %s::vector ASC
                        LIMIT 1;
                        """,
                        (vec_arr, tenant_id, target_corpus_ver, prompt_version, target_model, vec_arr),
                    )
                    row = cur.fetchone()
                    if row:
                        cache_id, bundle_data, sim = row[0], row[1], float(row[2])
                        logger.info(f"[CACHE CANDIDATE] Query='{query[:40]}' Sim={sim:.4f} (Threshold={threshold})")
                        if sim >= threshold:
                            bundle_dict = bundle_data if isinstance(bundle_data, dict) else json.loads(bundle_data)

                            # Verify citation freshness
                            if not self.verify_citations_freshness(cur, tenant_id, bundle_dict):
                                cur.execute("DELETE FROM query_cache WHERE id = %s;", (cache_id,))
                                conn.commit()
                                logger.info(f"[CACHE PURGE: STALE CITATIONS] Semantic match for Query='{query[:40]}'")
                                return None

                            cur.execute(
                                """
                                UPDATE query_cache
                                SET hit_count = hit_count + 1, last_hit_at = CURRENT_TIMESTAMP
                                WHERE id = %s;
                                """,
                                (cache_id,),
                            )
                            conn.commit()
                            logger.info(
                                f"[CACHE HIT: SEMANTIC] Query='{query[:40]}' Sim={sim:.4f}>={threshold} (Tenant: {tenant_id}, Corpus: {target_corpus_ver})"
                            )
                            return (bundle_dict, "semantic", sim)

        except Exception as e:
            logger.error(f"Cache lookup failed with error: {e}", exc_info=True)
            return None

        return None

    def store(
        self,
        query: str,
        tenant_id: str,
        response_bundle: Any,
        corpus_version: Optional[str] = None,
        prompt_version: str = "v1",
        embedding_model: Optional[str] = None,
        retrieval_config_hash: str = "default",
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        """
        Stores a verified response bundle in PostgreSQL query_cache with upsert semantics.
        Applies strict quality filtering: does not cache refusals or unverified answers.
        """
        if not self.config.enabled:
            return False

        # Convert to dict if Pydantic model
        if hasattr(response_bundle, "model_dump"):
            bundle_dict = response_bundle.model_dump()
        elif hasattr(response_bundle, "dict"):
            bundle_dict = response_bundle.dict()
        elif isinstance(response_bundle, dict):
            bundle_dict = response_bundle
        else:
            return False

        # Quality Gate Verification
        if bundle_dict.get("is_refusal", False) and not self.config.cache_refusals:
            return False

        eval_data = bundle_dict.get("evaluation", {})
        if isinstance(eval_data, dict):
            passed_gate = eval_data.get("passed_quality_gate", False)
            q_state = eval_data.get("quality_state", "unavailable")
            if not passed_gate or q_state != "passed":
                logger.info(
                    f"Skipping cache store: Query='{query[:40]}' quality gate not passed (gate={passed_gate}, state='{q_state}')."
                )
                return False

        ttl = ttl_seconds or self.config.ttl_seconds
        norm_query = normalize_query_text(query)
        target_model = embedding_model or self.config.embedding_model

        try:
            import numpy as np
            query_vec = self._get_embedding(query)
            vec_arr = np.array(query_vec, dtype=np.float32)

            with self._get_connection(tenant_id=tenant_id) as conn:
                target_corpus_ver = corpus_version or self.get_tenant_corpus_version(tenant_id, conn)

                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO query_cache (
                            tenant_id,
                            corpus_version,
                            embedding_model,
                            prompt_version,
                            retrieval_config_hash,
                            query_text,
                            normalized_query,
                            query_embedding,
                            response_bundle,
                            expires_at
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP + (%s || ' seconds')::interval)
                        ON CONFLICT (tenant_id, corpus_version, normalized_query, embedding_model, prompt_version)
                        DO UPDATE SET
                            response_bundle = EXCLUDED.response_bundle,
                            query_embedding = EXCLUDED.query_embedding,
                            expires_at = CURRENT_TIMESTAMP + (%s || ' seconds')::interval,
                            hit_count = query_cache.hit_count + 1,
                            last_hit_at = CURRENT_TIMESTAMP;
                        """,
                        (
                            tenant_id,
                            target_corpus_ver,
                            target_model,
                            prompt_version,
                            retrieval_config_hash,
                            query.strip(),
                            norm_query,
                            vec_arr,
                            json.dumps(bundle_dict),
                            ttl,
                            ttl,
                        ),
                    )
                conn.commit()
            logger.info(f"[CACHE STORED] Query='{query[:40]}' (Tenant: {tenant_id}, Corpus: {target_corpus_ver}, TTL={ttl}s)")
            return True
        except Exception as e:
            logger.warning(f"Failed to store entry in query_cache: {e}")
            return False

    def invalidate_tenant(self, tenant_id: str) -> int:
        """Purges all cached entries for a given tenant, or all tenants if '*' or None."""
        try:
            is_all = (tenant_id == "*" or tenant_id is None)
            with self._get_connection(tenant_id=None if is_all else tenant_id, is_platform_admin=is_all) as conn:
                with conn.cursor() as cur:
                    if tenant_id == "*" or tenant_id is None:
                        cur.execute("DELETE FROM query_cache;")
                    else:
                        cur.execute("DELETE FROM query_cache WHERE tenant_id = %s;", (tenant_id,))
                    deleted = cur.rowcount
                conn.commit()
            logger.info(f"Invalidated {deleted} cache entries for tenant '{tenant_id}'.")
            return deleted
        except Exception as e:
            logger.error(f"Failed to invalidate cache for tenant '{tenant_id}': {e}")
            return 0

    def invalidate_document(self, tenant_id: str, doc_id: str) -> int:
        """Purges cached query responses that cite the specified document for tenant_id."""
        try:
            with self._get_connection(tenant_id=tenant_id) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        DELETE FROM query_cache
                        WHERE tenant_id = %s
                          AND response_bundle::text LIKE %s;
                        """,
                        (tenant_id, f"%{doc_id}%"),
                    )
                    deleted = cur.rowcount
                conn.commit()
            logger.info(f"Invalidated {deleted} cache entries citing doc '{doc_id}' for tenant '{tenant_id}'.")
            return deleted
        except Exception as e:
            logger.error(f"Failed to invalidate cache for doc '{doc_id}': {e}")
            return 0

    def invalidate_query(self, query: str, tenant_id: str) -> int:
        """Purges cached query responses for a specific query text or normalized query for tenant_id."""
        try:
            norm_q = normalize_query_text(query)
            with self._get_connection(tenant_id=tenant_id) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        DELETE FROM query_cache
                        WHERE tenant_id = %s
                          AND (query_text = %s OR normalized_query = %s);
                        """,
                        (tenant_id, query.strip(), norm_q),
                    )
                    deleted = cur.rowcount
                conn.commit()
            logger.info(f"Invalidated {deleted} cache entries for query '{query[:40]}' (tenant '{tenant_id}').")
            return deleted
        except Exception as e:
            logger.error(f"Failed to invalidate cache for query '{query[:40]}': {e}")
            return 0


    def purge_expired(self) -> int:
        """Removes all cache entries whose expires_at timestamp has passed."""
        try:
            with self._get_connection(is_platform_admin=True) as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM query_cache WHERE expires_at <= CURRENT_TIMESTAMP;")
                    purged = cur.rowcount
                conn.commit()
            return purged
        except Exception as e:
            logger.error(f"Failed to purge expired cache entries: {e}")
            return 0

    def get_stats(self, tenant_id: Optional[str] = None) -> Dict[str, Any]:
        """Returns cache telemetry: total entries, total hits, and active entries."""
        try:
            is_all = not bool(tenant_id)
            with self._get_connection(tenant_id=tenant_id, is_platform_admin=is_all) as conn:
                with conn.cursor() as cur:
                    if tenant_id:
                        cur.execute(
                            """
                            SELECT COUNT(*), COALESCE(SUM(hit_count), 0),
                                   COUNT(*) FILTER (WHERE expires_at > CURRENT_TIMESTAMP)
                            FROM query_cache
                            WHERE tenant_id = %s;
                            """,
                            (tenant_id,),
                        )
                    else:
                        cur.execute(
                            """
                            SELECT COUNT(*), COALESCE(SUM(hit_count), 0),
                                   COUNT(*) FILTER (WHERE expires_at > CURRENT_TIMESTAMP)
                            FROM query_cache;
                            """
                        )
                    row = cur.fetchone()
                    total_entries, total_hits, active_entries = row[0], row[1], row[2]
            return {
                "total_entries": total_entries,
                "total_hits": total_hits,
                "active_entries": active_entries,
                "tenant_id": tenant_id or "all",
            }
        except Exception as e:
            return {"error": str(e)}
