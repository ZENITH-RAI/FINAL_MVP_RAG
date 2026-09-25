#!/usr/bin/env python3
"""
Maintenance & Re-indexing Utility for Enterprise Multi-Tenant RAG.
Rebuilds vector HNSW indexes, full-text search GIN indexes,
recomputes corpus fingerprints, and runs VACUUM ANALYZE for query optimization.
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import psycopg2


# PostgreSQL session-level advisory lock ID for reindexing operations
REINDEX_ADVISORY_LOCK_ID = 987654321


def run_reindex(
    tenant_id: Optional[str] = None,
    rebuild_vector: bool = True,
    rebuild_fts: bool = True,
    rebuild_corpus_stats: bool = True,
    vacuum: bool = True,
):
    print("====================================================================")
    print("         ENTERPRISE RAG DATABASE RE-INDEX & REBUILD UTILITY         ")
    print("====================================================================")

    try:
        from migrations.runner import get_db_connection
        conn = get_db_connection()
    except Exception as err:
        print(f"[REINDEX ERROR] Could not connect to database: {err}")
        return

    # psycopg2 needs autocommit for VACUUM and REINDEX in modern Postgres
    conn.autocommit = True
    lock_acquired = False

    try:
        with conn.cursor() as cur:
            cur.execute("SELECT pg_try_advisory_lock(%s);", (REINDEX_ADVISORY_LOCK_ID,))
            lock_row = cur.fetchone()
            if not lock_row or not lock_row[0]:
                print(f"[REINDEX ABORTED] Another reindex or maintenance operation is currently running (advisory lock {REINDEX_ADVISORY_LOCK_ID} is held).")
                return
            lock_acquired = True
            print(f"[LOCK] Acquired distributed advisory lock {REINDEX_ADVISORY_LOCK_ID}.")
        with conn.cursor() as cur:
            # 1. Rebuild HNSW Vector Indexes
            if rebuild_vector:
                print("\n[STEP 1] Re-indexing HNSW Vector Indexes...")
                t0 = time.perf_counter()
                try:
                    print("  - REINDEX INDEX idx_chunks_embedding_hnsw...")
                    cur.execute("REINDEX INDEX idx_chunks_embedding_hnsw;")
                except Exception as e:
                    print(f"    Notice: {e}")

                try:
                    print("  - REINDEX INDEX idx_query_cache_embedding_hnsw...")
                    cur.execute("REINDEX INDEX idx_query_cache_embedding_hnsw;")
                except Exception as e:
                    print(f"    Notice: {e}")
                print(f"  [DONE] Vector re-indexing completed in {time.perf_counter() - t0:.2f}s")

            # 2. Rebuild Full-Text Search GIN Index
            if rebuild_fts:
                print("\n[STEP 2] Re-indexing Lexical FTS GIN Indexes...")
                t0 = time.perf_counter()
                try:
                    print("  - REINDEX INDEX idx_chunks_fts...")
                    cur.execute("REINDEX INDEX idx_chunks_fts;")
                except Exception as e:
                    print(f"    Notice: {e}")
                print(f"  [DONE] FTS re-indexing completed in {time.perf_counter() - t0:.2f}s")

            # 3. Recalculate Tenant Corpus State
            if rebuild_corpus_stats:
                print("\n[STEP 3] Rebuilding Tenant Corpus Fingerprints & Counters...")
                tenant_clause = "WHERE tenant_id = %s" if tenant_id else ""
                params = (tenant_id,) if tenant_id else ()

                cur.execute(
                    f"""
                    SELECT tenant_id, COUNT(DISTINCT doc_id) as doc_count, COUNT(*) as chunk_count
                    FROM document_chunks
                    WHERE is_active = TRUE
                    {"AND tenant_id = %s" if tenant_id else ""}
                    GROUP BY tenant_id;
                    """,
                    params,
                )
                stats = cur.fetchall()
                for t_id, d_cnt, c_cnt in stats:
                    cur.execute(
                        """
                        INSERT INTO tenant_corpus_state (tenant_id, corpus_version, active_document_count, total_chunks, updated_at)
                        VALUES (%s, 'recomputed', %s, %s, CURRENT_TIMESTAMP)
                        ON CONFLICT (tenant_id) DO UPDATE SET
                            active_document_count = EXCLUDED.active_document_count,
                            total_chunks = EXCLUDED.total_chunks,
                            updated_at = CURRENT_TIMESTAMP;
                        """,
                        (t_id, d_cnt, c_cnt),
                    )
                    print(f"  - Tenant '{t_id}': {d_cnt} active docs, {c_cnt} active chunks")

            # 4. VACUUM ANALYZE to update query planner statistics
            if vacuum:
                print("\n[STEP 4] Running VACUUM ANALYZE on active tables...")
                t0 = time.perf_counter()
                for tbl in ["document_chunks", "document_versions", "tenant_corpus_state", "query_cache", "kg_nodes", "kg_edges"]:
                    try:
                        cur.execute(f"VACUUM ANALYZE {tbl};")
                        print(f"  - VACUUM ANALYZE {tbl} completed.")
                    except Exception as e:
                        print(f"  - VACUUM ANALYZE {tbl} skipped: {e}")
                print(f"  [DONE] VACUUM ANALYZE completed in {time.perf_counter() - t0:.2f}s")

    finally:
        if lock_acquired:
            try:
                with conn.cursor() as cur:
                    cur.execute("SELECT pg_advisory_unlock(%s);", (REINDEX_ADVISORY_LOCK_ID,))
                    print(f"[LOCK] Released distributed advisory lock {REINDEX_ADVISORY_LOCK_ID}.")
            except Exception as lock_err:
                print(f"[LOCK ERROR] Failed to release advisory lock: {lock_err}")
        conn.close()


def main():
    parser = argparse.ArgumentParser(description="RAG Database Maintenance & Re-indexing Utility")
    parser.add_argument("--tenant", help="Scope corpus recalculation to specific tenant")
    parser.add_argument("--no-vector", action="store_true", help="Skip vector index re-indexing")
    parser.add_argument("--no-fts", action="store_true", help="Skip FTS index re-indexing")
    parser.add_argument("--no-vacuum", action="store_true", help="Skip VACUUM ANALYZE")

    args = parser.parse_args()
    run_reindex(
        tenant_id=args.tenant,
        rebuild_vector=(not args.no_vector),
        rebuild_fts=(not args.no_fts),
        rebuild_corpus_stats=True,
        vacuum=(not args.no_vacuum),
    )


if __name__ == "__main__":
    main()
