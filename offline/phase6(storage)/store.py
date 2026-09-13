"""
Production Multi-Tenant PgVectorStore Implementation.
"""

import json
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psycopg2
from psycopg2.extras import Json

try:
    from .config import DatabaseConfig
    from .database import get_connection
except ImportError:
    from config import DatabaseConfig
    from database import get_connection


class PgVectorStore:
    """
    Multi-tenant vector store backed by PostgreSQL and pgvector.

    Features:
    - Multi-tenant isolation (all queries strictly scoped to tenant_id).
    - Full ACID transaction rollback on mid-batch failure.
    - Idempotent upsert via ON CONFLICT (tenant_id, doc_id, chunk_id).
    - HNSW-accelerated cosine similarity search.
    """

    def __init__(self, config: Optional[DatabaseConfig] = None):
        self.config = config or DatabaseConfig.from_env()

    def ingest_chunks(
        self,
        chunks: List[Dict[str, Any]],
        tenant_id: str,
        doc_id: Optional[str] = None,
        simulate_failure_at_index: Optional[int] = None,
    ) -> int:
        """
        Ingests a list of embedded chunks under a specific tenant.

        Guarantees:
        - Atomic Transaction: If any error occurs (or simulate_failure_at_index triggers),
          ROLLBACK is executed and zero chunks remain.
        - Idempotency: Duplicate chunk ingestion updates the record without duplicating rows.
        """
        if not chunks:
            return 0

        conn = get_connection(self.config)
        inserted_count = 0

        upsert_query = """
            INSERT INTO document_chunks (
                tenant_id, doc_id, chunk_id, chunk_index, total_chunks,
                page, section, content_type, text, metadata, embedding, updated_at
            ) VALUES (
                %(tenant_id)s, %(doc_id)s, %(chunk_id)s, %(chunk_index)s, %(total_chunks)s,
                %(page)s, %(section)s, %(content_type)s, %(text)s, %(metadata)s, %(embedding)s,
                CURRENT_TIMESTAMP
            )
            ON CONFLICT (tenant_id, doc_id, chunk_id) DO UPDATE SET
                chunk_index = EXCLUDED.chunk_index,
                total_chunks = EXCLUDED.total_chunks,
                page = EXCLUDED.page,
                section = EXCLUDED.section,
                content_type = EXCLUDED.content_type,
                text = EXCLUDED.text,
                metadata = EXCLUDED.metadata,
                embedding = EXCLUDED.embedding,
                updated_at = CURRENT_TIMESTAMP;
        """

        try:
            with conn.cursor() as cur:
                for idx, chunk in enumerate(chunks):
                    # Injected failure for Transaction Rollback Test
                    if simulate_failure_at_index is not None and idx == simulate_failure_at_index:
                        raise RuntimeError(
                            f"Simulated mid-ingestion failure at chunk index {idx} "
                            f"(chunk_id: {chunk.get('metadata', {}).get('chunk_id')})"
                        )

                    meta = chunk.get("metadata", {})
                    resolved_doc_id = doc_id or meta.get("doc_id") or "unknown_doc"
                    chunk_id = meta.get("chunk_id", f"chunk_{idx:06d}")
                    chunk_index = meta.get("chunk_index", idx)
                    total_chunks = meta.get("total_chunks", len(chunks))
                    page = meta.get("page")
                    section = meta.get("section")
                    content_type = meta.get("content_type", "text")
                    text = chunk["text"]
                    vector = chunk["embedding"]

                    # Convert vector to numpy float32 list if needed
                    vec_arr = np.array(vector, dtype=np.float32)

                    cur.execute(
                        upsert_query,
                        {
                            "tenant_id": tenant_id,
                            "doc_id": resolved_doc_id,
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
            conn.close()

    def similarity_search(
        self,
        query_vector: List[float],
        tenant_id: str,
        top_k: int = 3,
        threshold: float = 0.0,
        conn: Optional[Any] = None,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """
        Executes an HNSW-accelerated cosine similarity search strictly isolated to tenant_id.

        Returns:
            Tuple of (matched_chunks, latency_in_ms)
        """
        own_conn = False
        if conn is None:
            conn = get_connection(self.config)
            own_conn = True

        # Cosine similarity in pgvector: 1 - (embedding <=> query_vector)
        search_query = """
            SELECT
                doc_id,
                chunk_id,
                chunk_index,
                page,
                section,
                text,
                metadata,
                1 - (embedding <=> %(query_vector)s::vector) AS similarity_score
            FROM document_chunks
            WHERE tenant_id = %(tenant_id)s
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
                    score = float(row[7])
                    if score >= threshold:
                        results.append(
                            {
                                "doc_id": row[0],
                                "chunk_id": row[1],
                                "chunk_index": row[2],
                                "page": row[3],
                                "section": row[4],
                                "text": row[5],
                                "metadata": row[6],
                                "similarity_score": round(score, 4),
                            }
                        )

            return results, latency_ms

        finally:
            if own_conn:
                conn.close()

    def get_chunk_count(
        self,
        tenant_id: Optional[str] = None,
        doc_id: Optional[str] = None,
    ) -> int:
        """Returns total chunk count, optionally filtered by tenant_id and doc_id."""
        conn = get_connection(self.config)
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

                where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
                cur.execute(f"SELECT COUNT(*) FROM document_chunks {where_clause};", params)
                return cur.fetchone()[0]
        finally:
            conn.close()

    def clear_tenant(self, tenant_id: str) -> int:
        """Deletes all chunks belonging to a tenant."""
        conn = get_connection(self.config)
        try:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM document_chunks WHERE tenant_id = %s;", (tenant_id,))
                deleted = cur.rowcount
            conn.commit()
            return deleted
        finally:
            conn.close()
