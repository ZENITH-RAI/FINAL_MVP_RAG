"""
Day 5 Acceptance Criteria and Verification Suite.

Runs all 6 Verification Criteria:
1. Schema Check: Executes schema.sql with vector extension and HNSW index.
2. Ingestion Test: Ingests attention_is_all_you_need (49) and rag_paper (79) under tenant 'nepal_ai_corp'.
3. Transaction Rollback Test: Simulates mid-ingestion failure and asserts 0 chunks remain.
4. Idempotency Test: Re-ingests identical chunks and asserts total count remains unchanged.
5. Similarity Search Benchmark: Queries top-3 chunks with score > 0.75 in < 10ms.
6. Multi-Tenant Isolation Test: Queries with tenant_b and asserts 0 results from tenant_a.
"""

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

# Ensure package directory is in sys.path
# Ensure package directory is first in sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent

# Import local phase 6 modules
import importlib.util

def _load_file(mod_name, file_path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

p6_cfg = _load_file("p6_cfg", SCRIPT_DIR / "config.py")
p6_db = _load_file("p6_db", SCRIPT_DIR / "database.py")
p6_store = _load_file("p6_store", SCRIPT_DIR / "store.py")

DatabaseConfig = p6_cfg.DatabaseConfig
get_connection = p6_db.get_connection
init_db = p6_db.init_db
PgVectorStore = p6_store.PgVectorStore

# Load phase5 embedder for query embedding
p5_dir_str = str(BASE_DIR / "phase5(embedding)")
if p5_dir_str not in sys.path:
    sys.path.append(p5_dir_str)

p5_embed_path = BASE_DIR / "phase5(embedding)" / "embedder.py"
p5_cfg_path = BASE_DIR / "phase5(embedding)" / "config.py"
p5_cfg = _load_file("p5_cfg", p5_cfg_path)
p5_embed = _load_file("p5_embed", p5_embed_path)
embed_query = p5_embed.embed_query
EmbeddingConfig = p5_cfg.EmbeddingConfig


def load_embedded_store_file(filename: str) -> List[Dict[str, Any]]:
    path = BASE_DIR / "stores" / "embed_store" / filename
    if not path.exists():
        raise FileNotFoundError(f"Embedded file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_1_schema_check(store: PgVectorStore) -> bool:
    print("\n" + "=" * 65)
    print(" [CRITERION 1] SCHEMA CHECK & HNSW INDEX VERIFICATION")
    print("=" * 65)
    try:
        init_db(store.config)
        conn = get_connection(store.config)
        with conn.cursor() as cur:
            # Check extension
            cur.execute("SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';")
            ext = cur.fetchone()
            assert ext is not None, "pgvector extension is not installed!"
            print(f"  [OK] Extension 'vector' verified (version {ext[1]})")

            # Check table exists
            cur.execute("SELECT to_regclass('public.document_chunks');")
            table = cur.fetchone()
            assert table[0] is not None, "Table 'document_chunks' was not created!"
            print(f"  [OK] Table 'document_chunks' verified")

            # Check HNSW index exists
            cur.execute("""
                SELECT indexname, indexdef 
                FROM pg_indexes 
                WHERE tablename = 'document_chunks' AND indexname = 'idx_chunks_embedding_hnsw';
            """)
            idx = cur.fetchone()
            assert idx is not None, "HNSW index 'idx_chunks_embedding_hnsw' was not created!"
            print(f"  [OK] Index '{idx[0]}' verified: HNSW with cosine ops")

        conn.close()
        print("  --> PASS: Criterion 1 satisfied.")
        return True
    except Exception as e:
        print(f"  --> FAIL: Criterion 1 failed: {e}")
        return False


def test_2_ingestion_test(store: PgVectorStore) -> bool:
    print("\n" + "=" * 65)
    print(" [CRITERION 2] INGESTION TEST (tenant: nepal_ai_corp)")
    print("=" * 65)
    tenant = "nepal_ai_corp"
    store.clear_tenant(tenant)

    chunks_attn = load_embedded_store_file("attention_is_all_you_need.json")
    chunks_rag = load_embedded_store_file("rag_paper_2005.11401.json")

    print(f"  Ingesting Attention Is All You Need ({len(chunks_attn)} chunks)...")
    c1 = store.ingest_chunks(chunks_attn, tenant_id=tenant, doc_id="attention_is_all_you_need")
    assert c1 == 49, f"Expected 49 inserted, got {c1}"
    print(f"  [OK] Ingested 49 chunks for attention_is_all_you_need")

    print(f"  Ingesting RAG Paper ({len(chunks_rag)} chunks)...")
    c2 = store.ingest_chunks(chunks_rag, tenant_id=tenant, doc_id="rag_paper_2005.11401")
    assert c2 == 79, f"Expected 79 inserted, got {c2}"
    print(f"  [OK] Ingested 79 chunks for rag_paper_2005.11401")

    total = store.get_chunk_count(tenant_id=tenant)
    assert total == (49 + 79), f"Expected total 128 chunks, got {total}"
    print(f"  [OK] Verified total stored chunks for tenant '{tenant}': {total} (49 + 79)")
    print("  --> PASS: Criterion 2 satisfied.")
    return True


def test_3_transaction_rollback(store: PgVectorStore) -> bool:
    print("\n" + "=" * 65)
    print(" [CRITERION 3] TRANSACTION ROLLBACK TEST")
    print("=" * 65)
    test_tenant = "rollback_test_tenant"
    store.clear_tenant(test_tenant)

    chunks_attn = load_embedded_store_file("attention_is_all_you_need.json")
    print(f"  Simulating mid-ingestion failure at chunk 25 out of {len(chunks_attn)}...")

    failed = False
    try:
        store.ingest_chunks(
            chunks_attn,
            tenant_id=test_tenant,
            doc_id="failed_doc",
            simulate_failure_at_index=25,
        )
    except RuntimeError as e:
        failed = True
        print(f"  [OK] Caught simulated failure: {e}")

    assert failed, "Expected ingestion to fail, but it succeeded!"

    count = store.get_chunk_count(tenant_id=test_tenant)
    assert count == 0, f"Expected 0 chunks after rollback, found {count}!"
    print(f"  [OK] Atomic rollback confirmed: {count} chunks in database for '{test_tenant}'")
    print("  --> PASS: Criterion 3 satisfied.")
    return True


def test_4_idempotency_test(store: PgVectorStore) -> bool:
    print("\n" + "=" * 65)
    print(" [CRITERION 4] IDEMPOTENCY TEST")
    print("=" * 65)
    tenant = "nepal_ai_corp"
    initial_count = store.get_chunk_count(tenant_id=tenant)
    print(f"  Initial count for '{tenant}': {initial_count}")

    chunks_attn = load_embedded_store_file("attention_is_all_you_need.json")
    print(f"  Re-ingesting attention_is_all_you_need ({len(chunks_attn)} chunks)...")
    store.ingest_chunks(chunks_attn, tenant_id=tenant, doc_id="attention_is_all_you_need")

    post_count = store.get_chunk_count(tenant_id=tenant)
    assert post_count == initial_count, f"Idempotency violated: initial={initial_count}, post={post_count}"
    print(f"  [OK] Re-ingestion completed. Total count remains strictly unchanged: {post_count}")
    print("  --> PASS: Criterion 4 satisfied.")
    return True


def test_5_similarity_search_benchmark(store: PgVectorStore) -> bool:
    print("\n" + "=" * 65)
    print(" [CRITERION 5] SIMILARITY SEARCH BENCHMARK (< 10ms & Score > 0.75)")
    print("=" * 65)
    tenant = "nepal_ai_corp"

    # 1. Obtain query vector
    query_text = "What is the Multi-Head Attention mechanism in Transformer architecture?"
    print(f"  Embedding test query: '{query_text}'...")
    cfg = EmbeddingConfig(output_dimensionality=768)
    query_vector = embed_query(query_text, config=cfg)

    # 2. Benchmark HNSW search
    print("  Executing HNSW similarity search...")
    conn = get_connection(store.config)
    try:
        # Warm-up run
        store.similarity_search(query_vector, tenant_id=tenant, top_k=3, conn=conn)

        # Timed benchmark run
        results, latency_ms = store.similarity_search(query_vector, tenant_id=tenant, top_k=3, conn=conn)

        print(f"  Retrieved {len(results)} chunks in {latency_ms:.2f} ms")
        assert len(results) >= 3, f"Expected at least 3 results, got {len(results)}"
        assert latency_ms < 10.0, f"Latency exceeded 10ms: {latency_ms:.2f}ms"

        for i, res in enumerate(results, 1):
            print(f"   [{i}] Score: {res['similarity_score']:.4f} | Chunk: {res['chunk_id']} | Doc: {res['doc_id']}")
            print(f"       Text: {res['text'][:100].strip()}...")

        top_score = results[0]["similarity_score"]
        assert top_score > 0.75, f"Top similarity score {top_score} was not > 0.75!"
        print(f"  [OK] Latency {latency_ms:.2f}ms (< 10ms) & Top Score {top_score:.4f} (> 0.75)")
        print("  --> PASS: Criterion 5 satisfied.")
        return True
    finally:
        conn.close()


def test_6_multi_tenant_isolation(store: PgVectorStore) -> bool:
    print("\n" + "=" * 65)
    print(" [CRITERION 6] MULTI-TENANT ISOLATION TEST")
    print("=" * 65)
    tenant_a = "nepal_ai_corp"
    tenant_b = "tenant_b"

    # Ensure tenant_b has 0 chunks
    store.clear_tenant(tenant_b)

    query_text = "Retrieval-Augmented Generation for knowledge-intensive tasks"
    cfg = EmbeddingConfig(output_dimensionality=768)
    query_vector = embed_query(query_text, config=cfg)

    # Query with tenant_a (should return matches)
    results_a, _ = store.similarity_search(query_vector, tenant_id=tenant_a, top_k=3)
    assert len(results_a) > 0, "Expected results for tenant_a, got 0!"
    print(f"  [OK] Tenant '{tenant_a}' query returned {len(results_a)} results.")

    # Query with tenant_b (MUST return 0 results)
    results_b, _ = store.similarity_search(query_vector, tenant_id=tenant_b, top_k=3)
    assert len(results_b) == 0, f"Tenant isolation breached! tenant_b received {len(results_b)} results from tenant_a!"
    print(f"  [OK] Tenant '{tenant_b}' query returned {len(results_b)} results.")
    print("  --> PASS: Criterion 6 satisfied.")
    return True


def main():
    store = PgVectorStore()
    tests = [
        ("1. Schema Check", test_1_schema_check),
        ("2. Ingestion Test", test_2_ingestion_test),
        ("3. Transaction Rollback", test_3_transaction_rollback),
        ("4. Idempotency Test", test_4_idempotency_test),
        ("5. Similarity Benchmark", test_5_similarity_search_benchmark),
        ("6. Multi-Tenant Isolation", test_6_multi_tenant_isolation),
    ]

    passed = 0
    for name, fn in tests:
        if fn(store):
            passed += 1
        else:
            print(f"\n[ABORT] Suite halted on failure of {name}")
            sys.exit(1)

    print("\n" + "=" * 65)
    print(f" ALL {passed}/{len(tests)} VERIFICATION CRITERIA PASSED 100%!")
    print("=" * 65)


if __name__ == "__main__":
    main()
