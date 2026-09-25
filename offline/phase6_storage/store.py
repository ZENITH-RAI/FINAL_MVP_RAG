"""
Production Multi-Tenant PgVectorStore with Provenance, Versioning, and Atomic Swaps.
"""

from datetime import datetime, timezone
import json
import logging
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import psycopg2
from psycopg2.extras import Json

try:
    from .config import DatabaseConfig
    from .database import get_connection, set_connection_tenant_context, scoped_psycopg2_tenant
except ImportError:
    from config import DatabaseConfig
    from database import get_connection, set_connection_tenant_context, scoped_psycopg2_tenant

try:
    from core.provenance import compute_content_hash, compute_corpus_version, generate_run_id, generate_version_id
except Exception:
    import hashlib
    def compute_content_hash(c: Any) -> str:
        b = c.encode("utf-8") if isinstance(c, str) else bytes(c)
        return hashlib.sha256(b).hexdigest()
    def generate_version_id(h: str, r: Optional[str] = None) -> str:
        return f"v_{h[:16]}"
    def generate_run_id() -> str:
        import uuid
        return f"run_{uuid.uuid4().hex[:12]}"
    def compute_corpus_version(pairs: List[Tuple[str, str]]) -> str:
        if not pairs:
            return "corpus_empty_000000000000"
        s = ";".join(f"{d}:{v}" for d, v in sorted(pairs))
        return f"corpus_{hashlib.sha256(s.encode('utf-8')).hexdigest()[:16]}"

try:
    from core.lifecycle import (
        DocumentState,
        InvalidStateTransitionError,
        is_retrievable_state,
        normalize_document_state,
        validate_state_transition,
    )
except Exception:
    class DocumentState:  # type: ignore
        UPLOADING = "uploading"
        PROCESSING = "processing"
        ACTIVE = "active"
        INACTIVE = "inactive"
        QUARANTINED = "quarantined"
        FAILED = "failed"
        DELETED = "deleted"
    def normalize_document_state(s: Any) -> str:
        return str(s or "").strip().lower()
    def validate_state_transition(s: Any, d: Any, allow_same: bool = True) -> str:
        return str(d or "").strip().lower()
    def is_retrievable_state(s: Any) -> bool:
        return str(s or "").strip().lower() == "active"
    class InvalidStateTransitionError(ValueError):
        pass

logger = logging.getLogger(__name__)



def validate_embedding_vector(vector: Any, expected_dim: int = 768) -> np.ndarray:
    """
    Validates that an embedding vector is non-empty, strictly numeric, finite,
    and matches the expected dimensionality exactly.
    """
    if vector is None:
        raise ValueError("Embedding vector cannot be None.")
    if not isinstance(vector, (list, tuple, np.ndarray)):
        raise TypeError(f"Embedding vector must be a list/tuple/ndarray, got {type(vector).__name__}.")
    if len(vector) == 0:
        raise ValueError("Embedding vector is empty (length 0).")
    if len(vector) != expected_dim:
        raise ValueError(
            f"Embedding vector dimension mismatch: expected {expected_dim}, got {len(vector)}."
        )

    for i, val in enumerate(vector):
        if val is None:
            raise ValueError(f"Embedding vector contains None at component {i}.")
        if not isinstance(val, (int, float, np.floating)):
            raise TypeError(f"Embedding vector contains non-numeric type {type(val).__name__} at component {i}.")
        if math.isnan(val):
            raise ValueError(f"Embedding vector contains NaN at component {i}.")
        if math.isinf(val):
            raise ValueError(f"Embedding vector contains Infinity at component {i}.")

    return np.array(vector, dtype=np.float32)


class PgVectorStore:
    """
    Multi-tenant vector store backed by PostgreSQL and pgvector.

    Features:
    - Multi-tenant isolation (all queries strictly scoped to tenant_id).
    - Provenance & Document Versioning: Tracks doc_id, version_id, content_hash, and run_id.
    - Two-Phase Atomic Version-Swap: Ingestion stages chunks; swap activates new version
      and atomically deletes obsolete chunks without leaving stale remnants.
    - Zero Stale Chunks: Sorter replacement documents purge obsolete chunks completely.
    - Index Compatibility Guard: Rejects incompatible embedding models or dimensions.
    """

    def __init__(self, config: Optional[DatabaseConfig] = None):
        self.config = config or DatabaseConfig.from_env()

    def _prepare_conn(
        self,
        conn: Optional[Any],
        tenant_id: Optional[str] = None,
        is_platform_admin: bool = False,
    ) -> Tuple[Any, bool]:
        """Prepares database connection ensuring PostgreSQL RLS tenant context is established."""
        if conn is None:
            return get_connection(self.config, tenant_id=tenant_id, is_platform_admin=is_platform_admin), True
        if tenant_id or is_platform_admin:
            try:
                set_connection_tenant_context(conn, tenant_id=tenant_id, is_platform_admin=is_platform_admin)
            except Exception as e:
                logger.warning(f"[PGVECTOR_STORE] Failed to set tenant RLS context on existing connection: {e}")
        return conn, False

    def stage_chunks(
        self,
        chunks: List[Dict[str, Any]],
        tenant_id: str,
        doc_id: str,
        version_id: str,
        ingestion_run_id: str,
        content_hash: str,
        source_filename: str,
        parser_version: str = "docling_pymupdf_v1.0",
        chunker_version: str = "semantic_ast_v1.0",
        embedding_model: str = "models/gemini-embedding-001",
        embedding_dimension: Optional[int] = None,
        simulate_failure_at_index: Optional[int] = None,
        conn: Optional[Any] = None,
    ) -> int:
        """
        Stages embedded chunks for a new document version with is_active = FALSE.
        Validates all embedding vectors and ensures model/dimension index compatibility.
        """
        if not chunks:
            return 0

        # Auto-extract model and dimension from chunk metadata if not explicitly provided
        first_meta = chunks[0].get("metadata", {})
        chunk_model = first_meta.get("embedding_model") or chunks[0].get("embedding_model")
        if chunk_model and (embedding_model in ("models/text-embedding-004", "models/gemini-embedding-001", "gemini-embedding-001")):
            embedding_model = chunk_model

        chunk_dim = first_meta.get("embedding_dimension") or (len(chunks[0].get("embedding", [])) if chunks[0].get("embedding") else None)
        target_dim = embedding_dimension or chunk_dim or getattr(self.config, "vector_dimension", 768)

        # Pre-validate all vectors before any database interaction
        validated_vectors: List[np.ndarray] = []
        for idx, chunk in enumerate(chunks):
            vec = chunk.get("embedding")
            v_arr = validate_embedding_vector(vec, expected_dim=target_dim)
            validated_vectors.append(v_arr)

        conn, own_conn = self._prepare_conn(conn, tenant_id=tenant_id)

        stage_upsert_query = """
            INSERT INTO document_chunks (
                tenant_id, doc_id, version_id, chunk_id, chunk_index, total_chunks,
                page, section, content_type, text, metadata, embedding, is_active, updated_at
            ) VALUES (
                %(tenant_id)s, %(doc_id)s, %(version_id)s, %(chunk_id)s, %(chunk_index)s, %(total_chunks)s,
                %(page)s, %(section)s, %(content_type)s, %(text)s, %(metadata)s, %(embedding)s, FALSE, CURRENT_TIMESTAMP
            )
            ON CONFLICT (tenant_id, doc_id, version_id, chunk_id) DO UPDATE SET
                chunk_index = EXCLUDED.chunk_index,
                total_chunks = EXCLUDED.total_chunks,
                page = EXCLUDED.page,
                section = EXCLUDED.section,
                content_type = EXCLUDED.content_type,
                text = EXCLUDED.text,
                metadata = EXCLUDED.metadata,
                embedding = EXCLUDED.embedding,
                is_active = FALSE,
                updated_at = CURRENT_TIMESTAMP;
        """

        version_insert_query = """
            INSERT INTO document_versions (
                tenant_id, doc_id, version_id, content_hash, source_filename,
                ingestion_run_id, parser_version, chunker_version, embedding_model,
                embedding_dimension, chunk_count, state, updated_at
            ) VALUES (
                %(tenant_id)s, %(doc_id)s, %(version_id)s, %(content_hash)s, %(source_filename)s,
                %(ingestion_run_id)s, %(parser_version)s, %(chunker_version)s, %(embedding_model)s,
                %(embedding_dimension)s, %(chunk_count)s, 'staged', CURRENT_TIMESTAMP
            )
            ON CONFLICT (tenant_id, doc_id, version_id) DO UPDATE SET
                content_hash = EXCLUDED.content_hash,
                source_filename = EXCLUDED.source_filename,
                ingestion_run_id = EXCLUDED.ingestion_run_id,
                chunk_count = EXCLUDED.chunk_count,
                state = 'staged',
                updated_at = CURRENT_TIMESTAMP;
        """

        inserted_count = 0
        try:
            with conn.cursor() as cur:
                # 1. Compatibility check against active documents in corpus
                cur.execute(
                    """
                    SELECT dv.embedding_model, dv.embedding_dimension
                    FROM document_versions dv
                    WHERE dv.tenant_id = %s AND dv.state = 'active'
                    LIMIT 1;
                    """,
                    (tenant_id,),
                )
                active_info = cur.fetchone()
                if active_info:
                    active_model, active_dim = active_info[0], active_info[1]
                    norm_active = (active_model or "").replace("models/", "").lower()
                    norm_staging = (embedding_model or "").replace("models/", "").lower()
                    legacy_migration = {norm_active, norm_staging} == {"text-embedding-004", "gemini-embedding-001"}
                    if (norm_active != norm_staging and not legacy_migration) or active_dim != target_dim:
                        raise ValueError(
                            f"Index compatibility violation for tenant '{tenant_id}': "
                            f"Existing active corpus uses {active_model} ({active_dim}d), "
                            f"cannot stage {embedding_model} ({target_dim}d). Explicit reindexing required."
                        )

                # 2. Register / Update staged version record
                cur.execute(
                    version_insert_query,
                    {
                        "tenant_id": tenant_id,
                        "doc_id": doc_id,
                        "version_id": version_id,
                        "content_hash": content_hash,
                        "source_filename": source_filename,
                        "ingestion_run_id": ingestion_run_id,
                        "parser_version": parser_version,
                        "chunker_version": chunker_version,
                        "embedding_model": embedding_model,
                        "embedding_dimension": target_dim,
                        "chunk_count": len(chunks),
                    },
                )

                # 3. Insert chunks with is_active = FALSE
                for idx, chunk in enumerate(chunks):
                    if simulate_failure_at_index is not None and idx == simulate_failure_at_index:
                        raise RuntimeError(
                            f"Simulated mid-ingestion failure at chunk index {idx} "
                            f"(chunk_id: {chunk.get('metadata', {}).get('chunk_id')})"
                        )

                    meta = dict(chunk.get("metadata", {}))
                    meta["version_id"] = version_id
                    meta["tenant_id"] = tenant_id
                    meta["doc_id"] = doc_id
                    meta["content_hash"] = content_hash
                    meta["ingestion_run_id"] = ingestion_run_id

                    chunk_id = meta.get("chunk_id", f"chunk_{idx:06d}")
                    chunk_index = meta.get("chunk_index", idx)
                    total_chunks = meta.get("total_chunks", len(chunks))
                    page = meta.get("page")
                    section = meta.get("section")
                    content_type = meta.get("content_type", "text")
                    text = chunk["text"]
                    vec_arr = validated_vectors[idx]

                    cur.execute(
                        stage_upsert_query,
                        {
                            "tenant_id": tenant_id,
                            "doc_id": doc_id,
                            "version_id": version_id,
                            "chunk_id": chunk_id,
                            "chunk_index": chunk_index,
                            "total_chunks": total_chunks,
                            "page": page,
                            "section": section,
                            "content_type": content_type,
                            "text": text,
                            "metadata": Json(meta),
                            "embedding": vec_arr,
                        },
                    )
                    inserted_count += 1

            conn.commit()
            return inserted_count
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            if own_conn:
                conn.close()

    def commit_version_swap(
        self,
        tenant_id: str,
        doc_id: str,
        version_id: str,
        conn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Executes an atomic version swap in a single ACID transaction:
        1. Marks prior active version(s) in document_versions as 'superseded'.
        2. Deletes obsolete chunks from document_chunks where version_id != new_version_id.
           (Guarantees zero stale chunks if the replacement document became shorter).
        3. Sets is_active = TRUE on staged chunks for new_version_id.
        4. Marks new_version_id as 'active' in document_versions.
        5. Computes and updates tenant's corpus_version in tenant_corpus_state.
        """
        conn, own_conn = self._prepare_conn(conn, tenant_id=tenant_id)

        try:
            with conn.cursor() as cur:
                # 1. Supersede previous active versions
                cur.execute(
                    """
                    UPDATE document_versions
                    SET state = 'inactive', deactivated_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP
                    WHERE tenant_id = %s AND doc_id = %s AND version_id != %s AND state = 'active'
                    RETURNING version_id;
                    """,
                    (tenant_id, doc_id, version_id),
                )
                superseded_rows = cur.fetchall()
                superseded_versions = [r[0] for r in superseded_rows]

                # 2. Delete obsolete chunks belonging to old versions
                cur.execute(
                    """
                    DELETE FROM document_chunks
                    WHERE tenant_id = %s AND doc_id = %s AND version_id != %s;
                    """,
                    (tenant_id, doc_id, version_id),
                )
                deleted_chunks_count = cur.rowcount

                # 3. Activate new staged chunks
                cur.execute(
                    """
                    UPDATE document_chunks
                    SET is_active = TRUE, updated_at = CURRENT_TIMESTAMP
                    WHERE tenant_id = %s AND doc_id = %s AND version_id = %s;
                    """,
                    (tenant_id, doc_id, version_id),
                )
                activated_chunks_count = cur.rowcount

                # 4. Activate document version record
                cur.execute(
                    """
                    UPDATE document_versions
                    SET state = 'active', chunk_count = %s, activated_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP
                    WHERE tenant_id = %s AND doc_id = %s AND version_id = %s;
                    """,
                    (activated_chunks_count, tenant_id, doc_id, version_id),
                )

                # 5. Fetch all active doc versions for tenant to compute new corpus fingerprint
                cur.execute(
                    """
                    SELECT doc_id, version_id
                    FROM document_versions
                    WHERE tenant_id = %s AND state = 'active';
                    """,
                    (tenant_id,),
                )
                active_pairs = cur.fetchall()
                corpus_ver = compute_corpus_version([(r[0], r[1]) for r in active_pairs])

                # 6. Upsert tenant corpus state
                cur.execute(
                    """
                    INSERT INTO tenant_corpus_state (
                        tenant_id, corpus_version, active_document_count, total_chunks, updated_at
                    ) VALUES (
                        %s, %s, %s, %s, CURRENT_TIMESTAMP
                    )
                    ON CONFLICT (tenant_id) DO UPDATE SET
                        corpus_version = EXCLUDED.corpus_version,
                        active_document_count = EXCLUDED.active_document_count,
                        total_chunks = EXCLUDED.total_chunks,
                        updated_at = CURRENT_TIMESTAMP;
                    """,
                    (tenant_id, corpus_ver, len(active_pairs), activated_chunks_count),
                )

            conn.commit()
            return {
                "status": "committed",
                "tenant_id": tenant_id,
                "doc_id": doc_id,
                "active_version": version_id,
                "superseded_versions": superseded_versions,
                "deleted_obsolete_chunks": deleted_chunks_count,
                "activated_chunks": activated_chunks_count,
                "corpus_version": corpus_ver,
            }
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            if own_conn:
                conn.close()

    def rollback_staged_version(
        self,
        tenant_id: str,
        doc_id: str,
        version_id: str,
        conn: Optional[Any] = None,
    ) -> bool:
        """
        Discards staged chunks for a failed version and marks version record as 'failed'.
        Leaves any prior active document version completely untouched.
        """
        conn, own_conn = self._prepare_conn(conn, tenant_id=tenant_id)

        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM document_chunks
                    WHERE tenant_id = %s AND doc_id = %s AND version_id = %s AND is_active = FALSE;
                    """,
                    (tenant_id, doc_id, version_id),
                )
                cur.execute(
                    """
                    UPDATE document_versions
                    SET state = 'failed', updated_at = CURRENT_TIMESTAMP
                    WHERE tenant_id = %s AND doc_id = %s AND version_id = %s;
                    """,
                    (tenant_id, doc_id, version_id),
                )
            conn.commit()
            return True
        except Exception as e:
            conn.rollback()
            logger.warning(f"Rollback failed for {doc_id} version {version_id}: {e}")
            return False
        finally:
            if own_conn:
                conn.close()

    def atomic_ingest_document(
        self,
        chunks: List[Dict[str, Any]],
        tenant_id: str,
        doc_id: str,
        version_id: Optional[str] = None,
        content_hash: Optional[str] = None,
        source_filename: Optional[str] = None,
        ingestion_run_id: Optional[str] = None,
        embedding_model: str = "models/gemini-embedding-001",
        embedding_dimension: Optional[int] = None,
        simulate_failure_at_index: Optional[int] = None,
        conn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Atomic re-ingestion wrapper: stages chunks then commits the version swap.
        If staging or any validation fails, automatically rolls back staged data.
        """
        first_meta = chunks[0].get("metadata", {}) if chunks else {}
        chunk_model = first_meta.get("embedding_model") or (chunks[0].get("embedding_model") if chunks else None)
        if chunk_model and (embedding_model in ("models/text-embedding-004", "models/gemini-embedding-001", "gemini-embedding-001")):
            embedding_model = chunk_model

        chunk_dim = first_meta.get("embedding_dimension") or (len(chunks[0].get("embedding", [])) if chunks and chunks[0].get("embedding") else None)
        target_dim = embedding_dimension or chunk_dim or getattr(self.config, "vector_dimension", 768)
        run_id = ingestion_run_id or generate_run_id()
        c_hash = content_hash or compute_content_hash(
            "".join(c.get("text", "") for c in chunks)
        )
        ver_id = version_id or generate_version_id(c_hash, run_id)
        src_file = source_filename or f"{doc_id}.pdf"

        try:
            self.stage_chunks(
                chunks=chunks,
                tenant_id=tenant_id,
                doc_id=doc_id,
                version_id=ver_id,
                ingestion_run_id=run_id,
                content_hash=c_hash,
                source_filename=src_file,
                embedding_model=embedding_model,
                embedding_dimension=target_dim,
                simulate_failure_at_index=simulate_failure_at_index,
                conn=conn,
            )
            result = self.commit_version_swap(
                tenant_id=tenant_id,
                doc_id=doc_id,
                version_id=ver_id,
                conn=conn,
            )
            return result
        except Exception as e:
            self.rollback_staged_version(tenant_id=tenant_id, doc_id=doc_id, version_id=ver_id, conn=conn)
            raise e

    def ingest_chunks(
        self,
        chunks: List[Dict[str, Any]],
        tenant_id: str,
        doc_id: Optional[str] = None,
        simulate_failure_at_index: Optional[int] = None,
        conn: Optional[Any] = None,
    ) -> int:
        """
        Backward-compatible ingestion method executing atomic staging and swap.
        """
        if not chunks:
            return 0

        first_meta = chunks[0].get("metadata", {})
        resolved_doc_id = doc_id or first_meta.get("doc_id") or "unknown_doc"
        content_hash = first_meta.get("content_hash")
        version_id = first_meta.get("version_id")
        run_id = first_meta.get("ingestion_run_id")
        src_file = first_meta.get("source") or first_meta.get("original_filename")
        emb_model = first_meta.get("embedding_model") or chunks[0].get("embedding_model") or "models/gemini-embedding-001"
        emb_dim = first_meta.get("embedding_dimension") or (len(chunks[0].get("embedding", [])) if chunks[0].get("embedding") else 768)

        res = self.atomic_ingest_document(
            chunks=chunks,
            tenant_id=tenant_id,
            doc_id=resolved_doc_id,
            version_id=version_id,
            content_hash=content_hash,
            source_filename=src_file,
            ingestion_run_id=run_id,
            embedding_model=emb_model,
            embedding_dimension=emb_dim,
            simulate_failure_at_index=simulate_failure_at_index,
            conn=conn,
        )
        return res.get("activated_chunks", len(chunks))

    def similarity_search(
        self,
        query_vector: List[float],
        tenant_id: str,
        top_k: int = 3,
        threshold: float = 0.0,
        conn: Optional[Any] = None,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """
        Executes an HNSW-accelerated cosine similarity search strictly isolated to tenant_id
        and restricted only to active chunks (is_active = TRUE).
        """
        validate_embedding_vector(query_vector, expected_dim=getattr(self.config, "vector_dimension", 768))

        conn, own_conn = self._prepare_conn(conn, tenant_id=tenant_id)

        search_query = """
            SELECT
                doc_id,
                chunk_id,
                version_id,
                chunk_index,
                page,
                section,
                text,
                metadata,
                1 - (embedding <=> %(query_vector)s::vector) AS similarity_score
            FROM document_chunks
            WHERE tenant_id = %(tenant_id)s
              AND is_active = TRUE
            ORDER BY embedding <=> %(query_vector)s::vector ASC
            LIMIT %(top_k)s;
        """

        results: List[Dict[str, Any]] = []
        try:
            with conn.cursor() as cur:
                vec_arr = np.array(query_vector, dtype=np.float32)
                start_time = time.perf_counter()
                cur.execute(
                    search_query,
                    {
                        "query_vector": vec_arr,
                        "tenant_id": tenant_id,
                        "top_k": top_k,
                    },
                )
                rows = cur.fetchall()
                latency_ms = (time.perf_counter() - start_time) * 1000.0

                for row in rows:
                    score = float(row[8])
                    if score >= threshold:
                        meta = row[7] if isinstance(row[7], dict) else json.loads(row[7])
                        results.append(
                            {
                                "doc_id": row[0],
                                "chunk_id": row[1],
                                "version_id": row[2],
                                "chunk_index": row[3],
                                "page": row[4],
                                "section": row[5],
                                "text": row[6],
                                "metadata": meta,
                                "similarity_score": round(score, 4),
                            }
                        )

            return results, latency_ms
        finally:
            if own_conn:
                conn.close()

    def get_active_corpus_version(self, tenant_id: str) -> str:
        """Returns the current active corpus fingerprint for a tenant."""
        conn = get_connection(self.config, tenant_id=tenant_id)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT corpus_version FROM tenant_corpus_state WHERE tenant_id = %s;",
                    (tenant_id,),
                )
                row = cur.fetchone()
                if row:
                    return row[0]
                # If not cached in state table, compute from active versions
                cur.execute(
                    "SELECT doc_id, version_id FROM document_versions WHERE tenant_id = %s AND state = 'active';",
                    (tenant_id,),
                )
                pairs = cur.fetchall()
                return compute_corpus_version([(p[0], p[1]) for p in pairs])
        finally:
            conn.close()

    def get_chunk_count(
        self,
        tenant_id: Optional[str] = None,
        doc_id: Optional[str] = None,
        active_only: bool = True,
    ) -> int:
        """Returns chunk count, optionally filtered by tenant_id, doc_id, and active status."""
        conn = get_connection(self.config, tenant_id=tenant_id, is_platform_admin=(tenant_id is None))
        try:
            with conn.cursor() as cur:
                conditions = []
                params = {}
                if tenant_id:
                    conditions.append("tenant_id = %(tenant_id)s")
                    params["tenant_id"] = tenant_id
                if doc_id:
                    conditions.append("doc_id = %(doc_id)s")
                    params["doc_id"] = doc_id
                if active_only:
                    conditions.append("is_active = TRUE")

                where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
                cur.execute(f"SELECT COUNT(*) FROM document_chunks {where_clause};", params)
                return cur.fetchone()[0]
        finally:
            conn.close()

    def clear_tenant(self, tenant_id: str) -> int:
        """Deletes all chunks, versions, and corpus state belonging to a tenant."""
        conn = get_connection(self.config, tenant_id=tenant_id)
        try:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM document_chunks WHERE tenant_id = %s;", (tenant_id,))
                deleted = cur.rowcount
                cur.execute("DELETE FROM document_versions WHERE tenant_id = %s;", (tenant_id,))
                cur.execute("DELETE FROM tenant_corpus_state WHERE tenant_id = %s;", (tenant_id,))
            conn.commit()
            return deleted
        finally:
            conn.close()

    # -------------------------------------------------------------------------
    # LIFECYCLE, RETENTION, AND RECOVERY METHODS
    # -------------------------------------------------------------------------
    def _update_corpus_state_tx(self, cur: Any, tenant_id: str) -> str:
        """
        Recomputes active corpus fingerprint from all active document versions
        and updates tenant_corpus_state within the active transaction.
        """
        cur.execute(
            """
            SELECT doc_id, version_id
            FROM document_versions
            WHERE tenant_id = %s AND state = 'active';
            """,
            (tenant_id,),
        )
        active_pairs = cur.fetchall()
        corpus_ver = compute_corpus_version([(r[0], r[1]) for r in active_pairs])

        cur.execute(
            """
            SELECT COUNT(*) FROM document_chunks
            WHERE tenant_id = %s AND is_active = TRUE;
            """,
            (tenant_id,),
        )
        cnt_row = cur.fetchone()
        active_chunks_count = cnt_row[0] if cnt_row else 0

        cur.execute(
            """
            INSERT INTO tenant_corpus_state (
                tenant_id, corpus_version, active_document_count, total_chunks, updated_at
            ) VALUES (
                %s, %s, %s, %s, CURRENT_TIMESTAMP
            )
            ON CONFLICT (tenant_id) DO UPDATE SET
                corpus_version = EXCLUDED.corpus_version,
                active_document_count = EXCLUDED.active_document_count,
                total_chunks = EXCLUDED.total_chunks,
                updated_at = CURRENT_TIMESTAMP;
            """,
            (tenant_id, corpus_ver, len(active_pairs), active_chunks_count),
        )
        return corpus_ver

    def _record_lifecycle_event(
        self,
        cur: Any,
        tenant_id: str,
        doc_id: str,
        version_id: str,
        event_type: str,
        from_state: Optional[str],
        to_state: str,
        principal_id: Optional[str] = None,
        reason: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Inserts a record into document_lifecycle_events if the table exists."""
        try:
            cur.execute(
                """
                INSERT INTO document_lifecycle_events (
                    tenant_id, doc_id, version_id, event_type, from_state, to_state, principal_id, reason, details
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    tenant_id,
                    doc_id,
                    version_id,
                    event_type,
                    from_state,
                    to_state,
                    principal_id,
                    reason,
                    Json(details or {}),
                ),
            )
        except Exception as e:
            logger.debug(f"Lifecycle event recording skipped: {e}")

    def soft_delete_document(
        self,
        tenant_id: str,
        doc_id: str,
        principal_id: Optional[str] = None,
        retention_days: int = 30,
        conn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Soft deletes a document:
        - Sets state='deleted', deleted_at=now, retention_until=now + retention_days.
        - Sets is_active=FALSE on all its chunks in document_chunks.
        - Atomically updates tenant_corpus_state.
        - Records lifecycle event in document_lifecycle_events.
        """
        conn, own_conn = self._prepare_conn(conn, tenant_id=tenant_id)

        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT version_id, state
                    FROM document_versions
                    WHERE tenant_id = %s AND doc_id = %s
                    ORDER BY updated_at DESC
                    LIMIT 1;
                    """,
                    (tenant_id, doc_id),
                )
                row = cur.fetchone()
                if not row:
                    raise ValueError(f"Document '{doc_id}' not found for tenant '{tenant_id}'.")

                ver_id, current_state = row[0], row[1]
                validate_state_transition(current_state, DocumentState.DELETED)

                cur.execute(
                    """
                    UPDATE document_versions
                    SET state = 'deleted',
                        deleted_at = CURRENT_TIMESTAMP,
                        deleted_by = %s,
                        retention_until = CURRENT_TIMESTAMP + (%s || ' days')::interval,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE tenant_id = %s AND doc_id = %s
                    RETURNING retention_until;
                    """,
                    (principal_id, retention_days, tenant_id, doc_id),
                )
                retention_res = cur.fetchone()
                retention_until_ts = retention_res[0].isoformat() if retention_res and retention_res[0] else None

                cur.execute(
                    """
                    UPDATE document_chunks
                    SET is_active = FALSE, updated_at = CURRENT_TIMESTAMP
                    WHERE tenant_id = %s AND doc_id = %s;
                    """,
                    (tenant_id, doc_id),
                )
                deactivated_chunks = cur.rowcount

                new_corpus_ver = self._update_corpus_state_tx(cur, tenant_id)

                self._record_lifecycle_event(
                    cur=cur,
                    tenant_id=tenant_id,
                    doc_id=doc_id,
                    version_id=ver_id,
                    event_type="DOCUMENT_SOFT_DELETE",
                    from_state=current_state,
                    to_state=DocumentState.DELETED.value,
                    principal_id=principal_id,
                    details={"retention_days": retention_days, "deactivated_chunks": deactivated_chunks},
                )

            conn.commit()
            return {
                "status": "soft_deleted",
                "tenant_id": tenant_id,
                "doc_id": doc_id,
                "version_id": ver_id,
                "deactivated_chunks": deactivated_chunks,
                "retention_until": retention_until_ts,
                "corpus_version": new_corpus_ver,
            }
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            if own_conn:
                conn.close()

    def restore_document(
        self,
        tenant_id: str,
        doc_id: str,
        principal_id: Optional[str] = None,
        conn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Restores a soft-deleted or inactive document back to 'active' state:
        - Validates that retention window has not expired.
        - Sets state='active', clears deleted_at and retention_until.
        - Sets is_active=TRUE on its chunks.
        - Atomically updates tenant_corpus_state.
        - Records lifecycle event in document_lifecycle_events.
        """
        conn, own_conn = self._prepare_conn(conn, tenant_id=tenant_id)

        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT version_id, state, retention_until
                    FROM document_versions
                    WHERE tenant_id = %s AND doc_id = %s
                    ORDER BY updated_at DESC
                    LIMIT 1;
                    """,
                    (tenant_id, doc_id),
                )
                row = cur.fetchone()
                if not row:
                    raise ValueError(f"Document '{doc_id}' not found for tenant '{tenant_id}'.")

                ver_id, current_state, retention_until = row[0], row[1], row[2]
                validate_state_transition(current_state, DocumentState.ACTIVE)

                if retention_until is not None:
                    cur.execute("SELECT CURRENT_TIMESTAMP > %s;", (retention_until,))
                    res = cur.fetchone()
                    if res and res[0]:
                        raise ValueError(
                            f"Cannot restore document '{doc_id}': Retention period expired at {retention_until}."
                        )

                cur.execute(
                    """
                    UPDATE document_versions
                    SET state = 'active',
                        deleted_at = NULL,
                        deleted_by = NULL,
                        retention_until = NULL,
                        activated_at = CURRENT_TIMESTAMP,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE tenant_id = %s AND doc_id = %s AND version_id = %s;
                    """,
                    (tenant_id, doc_id, ver_id),
                )

                cur.execute(
                    """
                    UPDATE document_chunks
                    SET is_active = TRUE, updated_at = CURRENT_TIMESTAMP
                    WHERE tenant_id = %s AND doc_id = %s AND version_id = %s;
                    """,
                    (tenant_id, doc_id, ver_id),
                )
                reactivated_chunks = cur.rowcount

                new_corpus_ver = self._update_corpus_state_tx(cur, tenant_id)

                self._record_lifecycle_event(
                    cur=cur,
                    tenant_id=tenant_id,
                    doc_id=doc_id,
                    version_id=ver_id,
                    event_type="DOCUMENT_RESTORE",
                    from_state=current_state,
                    to_state=DocumentState.ACTIVE.value,
                    principal_id=principal_id,
                    details={"reactivated_chunks": reactivated_chunks},
                )

            conn.commit()
            return {
                "status": "restored",
                "tenant_id": tenant_id,
                "doc_id": doc_id,
                "version_id": ver_id,
                "reactivated_chunks": reactivated_chunks,
                "corpus_version": new_corpus_ver,
            }
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            if own_conn:
                conn.close()

    def deactivate_document(
        self,
        tenant_id: str,
        doc_id: str,
        principal_id: Optional[str] = None,
        conn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Deactivates an active document without soft deletion.
        Excludes it from retrieval while retaining all metadata and chunks.
        """
        conn, own_conn = self._prepare_conn(conn, tenant_id=tenant_id)

        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT version_id, state
                    FROM document_versions
                    WHERE tenant_id = %s AND doc_id = %s AND state = 'active'
                    ORDER BY updated_at DESC
                    LIMIT 1;
                    """,
                    (tenant_id, doc_id),
                )
                row = cur.fetchone()
                if not row:
                    raise ValueError(f"Active document '{doc_id}' not found for tenant '{tenant_id}'.")

                ver_id, current_state = row[0], row[1]
                validate_state_transition(current_state, DocumentState.INACTIVE)

                cur.execute(
                    """
                    UPDATE document_versions
                    SET state = 'inactive',
                        deactivated_at = CURRENT_TIMESTAMP,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE tenant_id = %s AND doc_id = %s AND version_id = %s;
                    """,
                    (tenant_id, doc_id, ver_id),
                )

                cur.execute(
                    """
                    UPDATE document_chunks
                    SET is_active = FALSE, updated_at = CURRENT_TIMESTAMP
                    WHERE tenant_id = %s AND doc_id = %s AND version_id = %s;
                    """,
                    (tenant_id, doc_id, ver_id),
                )
                deactivated_chunks = cur.rowcount

                new_corpus_ver = self._update_corpus_state_tx(cur, tenant_id)

                self._record_lifecycle_event(
                    cur=cur,
                    tenant_id=tenant_id,
                    doc_id=doc_id,
                    version_id=ver_id,
                    event_type="DOCUMENT_DEACTIVATE",
                    from_state=current_state,
                    to_state=DocumentState.INACTIVE.value,
                    principal_id=principal_id,
                    details={"deactivated_chunks": deactivated_chunks},
                )

            conn.commit()
            return {
                "status": "deactivated",
                "tenant_id": tenant_id,
                "doc_id": doc_id,
                "version_id": ver_id,
                "deactivated_chunks": deactivated_chunks,
                "corpus_version": new_corpus_ver,
            }
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            if own_conn:
                conn.close()

    def quarantine_document(
        self,
        tenant_id: str,
        doc_id: str,
        reason: str = "Security or policy quarantine",
        principal_id: Optional[str] = None,
        conn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Quarantines a document: isolates it from retrieval and records quarantine reason.
        """
        conn, own_conn = self._prepare_conn(conn, tenant_id=tenant_id)

        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT version_id, state
                    FROM document_versions
                    WHERE tenant_id = %s AND doc_id = %s
                    ORDER BY updated_at DESC
                    LIMIT 1;
                    """,
                    (tenant_id, doc_id),
                )
                row = cur.fetchone()
                if not row:
                    raise ValueError(f"Document '{doc_id}' not found for tenant '{tenant_id}'.")

                ver_id, current_state = row[0], row[1]
                validate_state_transition(current_state, DocumentState.QUARANTINED)

                cur.execute(
                    """
                    UPDATE document_versions
                    SET state = 'quarantined',
                        quarantined_at = CURRENT_TIMESTAMP,
                        quarantine_reason = %s,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE tenant_id = %s AND doc_id = %s;
                    """,
                    (reason, tenant_id, doc_id),
                )

                cur.execute(
                    """
                    UPDATE document_chunks
                    SET is_active = FALSE, updated_at = CURRENT_TIMESTAMP
                    WHERE tenant_id = %s AND doc_id = %s;
                    """,
                    (tenant_id, doc_id),
                )
                deactivated_chunks = cur.rowcount

                new_corpus_ver = self._update_corpus_state_tx(cur, tenant_id)

                self._record_lifecycle_event(
                    cur=cur,
                    tenant_id=tenant_id,
                    doc_id=doc_id,
                    version_id=ver_id,
                    event_type="DOCUMENT_QUARANTINE",
                    from_state=current_state,
                    to_state=DocumentState.QUARANTINED.value,
                    principal_id=principal_id,
                    reason=reason,
                    details={"deactivated_chunks": deactivated_chunks},
                )

            conn.commit()
            return {
                "status": "quarantined",
                "tenant_id": tenant_id,
                "doc_id": doc_id,
                "version_id": ver_id,
                "reason": reason,
                "deactivated_chunks": deactivated_chunks,
                "corpus_version": new_corpus_ver,
            }
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            if own_conn:
                conn.close()

    def purge_document(
        self,
        tenant_id: str,
        doc_id: str,
        principal_id: Optional[str] = None,
        force: bool = False,
        conn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Permanently purges a document and all associated chunks from the database:
        - Enforces retention period expiration unless force=True.
        - Deletes rows from document_chunks and document_versions.
        - Updates tenant_corpus_state.
        - Records irreversible purge event.
        """
        conn, own_conn = self._prepare_conn(conn, tenant_id=tenant_id)

        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT version_id, state, retention_until
                    FROM document_versions
                    WHERE tenant_id = %s AND doc_id = %s
                    ORDER BY updated_at DESC
                    LIMIT 1;
                    """,
                    (tenant_id, doc_id),
                )
                row = cur.fetchone()
                if not row:
                    raise ValueError(f"Document '{doc_id}' not found for tenant '{tenant_id}'.")

                ver_id, current_state, retention_until = row[0], row[1], row[2]

                if not force:
                    if current_state != DocumentState.DELETED.value:
                        raise ValueError(
                            f"Cannot purge document '{doc_id}': Document must be in 'deleted' state first (current: '{current_state}')."
                        )
                    if retention_until is not None:
                        cur.execute("SELECT CURRENT_TIMESTAMP < %s;", (retention_until,))
                        still_retained = cur.fetchone()[0]
                        if still_retained:
                            raise ValueError(
                                f"Cannot purge document '{doc_id}': Retention window active until {retention_until}. Use force=True to override."
                            )

                cur.execute(
                    "DELETE FROM document_chunks WHERE tenant_id = %s AND doc_id = %s;",
                    (tenant_id, doc_id),
                )
                deleted_chunks = cur.rowcount

                cur.execute(
                    "DELETE FROM document_versions WHERE tenant_id = %s AND doc_id = %s;",
                    (tenant_id, doc_id),
                )
                deleted_versions = cur.rowcount

                new_corpus_ver = self._update_corpus_state_tx(cur, tenant_id)

                self._record_lifecycle_event(
                    cur=cur,
                    tenant_id=tenant_id,
                    doc_id=doc_id,
                    version_id=ver_id,
                    event_type="DOCUMENT_PURGE",
                    from_state=current_state,
                    to_state="purged",
                    principal_id=principal_id,
                    details={"deleted_chunks": deleted_chunks, "deleted_versions": deleted_versions, "forced": force},
                )

            conn.commit()
            return {
                "status": "purged",
                "tenant_id": tenant_id,
                "doc_id": doc_id,
                "deleted_chunks": deleted_chunks,
                "deleted_versions": deleted_versions,
                "corpus_version": new_corpus_ver,
            }
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            if own_conn:
                conn.close()

    def purge_expired_retention(
        self,
        tenant_id: Optional[str] = None,
        conn: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """
        Scans for documents in 'deleted' state whose retention_until has passed
        and executes irreversible purge.
        """
        conn, own_conn = self._prepare_conn(conn, tenant_id=tenant_id, is_platform_admin=(tenant_id is None))

        purged_records = []
        try:
            with conn.cursor() as cur:
                query = """
                    SELECT tenant_id, doc_id
                    FROM document_versions
                    WHERE state = 'deleted' AND retention_until <= CURRENT_TIMESTAMP
                """
                params = []
                if tenant_id:
                    query += " AND tenant_id = %s"
                    params.append(tenant_id)

                cur.execute(query, params)
                expired_docs = cur.fetchall()

            for t_id, d_id in expired_docs:
                try:
                    res = self.purge_document(tenant_id=t_id, doc_id=d_id, force=True, conn=conn)
                    purged_records.append(res)
                except Exception as p_err:
                    logger.warning(f"Failed to purge expired doc '{d_id}' for tenant '{t_id}': {p_err}")

            return purged_records
        finally:
            if own_conn:
                conn.close()

    def get_document_lifecycle(
        self,
        tenant_id: str,
        doc_id: str,
        conn: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """Returns complete lifecycle record and event history for a document."""
        conn, own_conn = self._prepare_conn(conn, tenant_id=tenant_id)

        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT doc_id, version_id, state, content_hash, source_filename,
                           chunk_count, created_at, updated_at, deleted_at, deleted_by,
                           retention_until, quarantined_at, quarantine_reason, activated_at, deactivated_at
                    FROM document_versions
                    WHERE tenant_id = %s AND doc_id = %s
                    ORDER BY updated_at DESC
                    LIMIT 1;
                    """,
                    (tenant_id, doc_id),
                )
                row = cur.fetchone()
                if not row:
                    return None

                doc_info = {
                    "tenant_id": tenant_id,
                    "doc_id": row[0],
                    "version_id": row[1],
                    "state": row[2],
                    "content_hash": row[3],
                    "source_filename": row[4],
                    "chunk_count": row[5],
                    "created_at": row[6].isoformat() if row[6] else None,
                    "updated_at": row[7].isoformat() if row[7] else None,
                    "deleted_at": row[8].isoformat() if row[8] else None,
                    "deleted_by": row[9],
                    "retention_until": row[10].isoformat() if row[10] else None,
                    "quarantined_at": row[11].isoformat() if row[11] else None,
                    "quarantine_reason": row[12],
                    "activated_at": row[13].isoformat() if row[13] else None,
                    "deactivated_at": row[14].isoformat() if row[14] else None,
                }

                try:
                    cur.execute(
                        """
                        SELECT event_type, from_state, to_state, principal_id, reason, details, created_at
                        FROM document_lifecycle_events
                        WHERE tenant_id = %s AND doc_id = %s
                        ORDER BY created_at ASC;
                        """,
                        (tenant_id, doc_id),
                    )
                    ev_rows = cur.fetchall()
                    events = []
                    for er in ev_rows:
                        events.append({
                            "event_type": er[0],
                            "from_state": er[1],
                            "to_state": er[2],
                            "principal_id": er[3],
                            "reason": er[4],
                            "details": er[5] if isinstance(er[5], dict) else json.loads(er[5] or "{}"),
                            "timestamp": er[6].isoformat() if er[6] else None,
                        })
                    doc_info["events"] = events
                except Exception:
                    doc_info["events"] = []

                return doc_info
        finally:
            if own_conn:
                conn.close()

    def list_tenant_documents(
        self,
        tenant_id: str,
        state: Optional[str] = None,
        conn: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """Returns all documents for a tenant, optionally filtered by state."""
        conn, own_conn = self._prepare_conn(conn, tenant_id=tenant_id)

        try:
            with conn.cursor() as cur:
                query = """
                    SELECT doc_id, version_id, state, content_hash, source_filename,
                           chunk_count, created_at, updated_at, deleted_at, retention_until,
                           quarantine_reason, activated_at
                    FROM document_versions
                    WHERE tenant_id = %s
                """
                params: List[Any] = [tenant_id]
                if state:
                    query += " AND state = %s"
                    params.append(normalize_document_state(state).value)
                query += " ORDER BY updated_at DESC;"

                cur.execute(query, params)
                rows = cur.fetchall()

                docs = []
                for r in rows:
                    docs.append({
                        "tenant_id": tenant_id,
                        "doc_id": r[0],
                        "version_id": r[1],
                        "state": r[2],
                        "content_hash": r[3],
                        "source_filename": r[4],
                        "chunk_count": r[5],
                        "created_at": r[6].isoformat() if r[6] else None,
                        "updated_at": r[7].isoformat() if r[7] else None,
                        "deleted_at": r[8].isoformat() if r[8] else None,
                        "retention_until": r[9].isoformat() if r[9] else None,
                        "quarantine_reason": r[10],
                        "activated_at": r[11].isoformat() if r[11] else None,
                    })
                return docs
        finally:
            if own_conn:
                conn.close()

