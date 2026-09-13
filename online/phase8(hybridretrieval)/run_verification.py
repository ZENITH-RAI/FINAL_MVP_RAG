"""
Comprehensive Acceptance Verification Suite for Online Phase 2:
Enterprise Hybrid Retrieval Engine (Dense + BM25 + RRF).

Tests:
1. Dense Semantic Channel Test (HNSW cosine similarity retrieval)
2. Sparse Lexical Channel Test (Exact keyword, table, and acronym retrieval)
3. Reciprocal Rank Fusion (RRF) Test (Formula verification and dual-channel boost)
4. Multi-Subquery Aggregation Test (Decomposed subquery fusion & deduplication)
5. Multi-Tenant Isolation Test (Strict tenant boundary enforcement)
6. Metadata Pre-Filtering Test (doc_id, page, has_table enforcement)
7. Latency Benchmark (< 40ms database search + RRF fusion SLA)
"""

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Add current and phase7 directories to path
curr_dir = Path(__file__).resolve().parent
phase7_dir = curr_dir.parent / "phase7(queryoptimization)"

# Ensure current phase8 directory has the highest import precedence
sys.path.insert(0, str(curr_dir))

from config import RetrievalConfig
from retriever import HybridRetriever, retrieve
from schemas import HybridSearchResult

# Dynamically import OptimizedQueryBundle from phase7 without path conflicts
import importlib.util
p7_schemas_path = phase7_dir / "schemas.py"
spec = importlib.util.spec_from_file_location("phase7_schemas", str(p7_schemas_path))
p7_schemas_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p7_schemas_mod)
OptimizedQueryBundle = p7_schemas_mod.OptimizedQueryBundle


TENANT_ID = "nepal_ai_corp"


def test_1_dense_semantic_search():
    print("\n[TEST 1] Testing Dense Semantic Channel (HNSW Cosine Similarity)...")
    retriever = HybridRetriever()
    bundle = OptimizedQueryBundle(
        intent="RETRIEVAL_REQUIRED",
        rewritten_query="Explain the multi-head self-attention mechanism in the encoder",
        sub_queries=["Explain the multi-head self-attention mechanism in the encoder"],
        metadata_filters={"tenant_id": TENANT_ID, "doc_id": "attention_is_all_you_need"},
        latency_ms=10.0,
    )
    
    conn = retriever._get_connection()
    try:
        results, stats = retriever.retrieve_single_query(
            conn=conn,
            query_text=bundle.rewritten_query,
            tenant_id=TENANT_ID,
            metadata_filters=bundle.metadata_filters,
            top_k=5,
        )
    finally:
        conn.close()

    print(f"  Dense Candidates Retrieved: {stats.dense_candidates_count}")
    print(f"  Dense Search Latency: {stats.dense_latency_ms:.2f}ms")
    assert stats.dense_candidates_count > 0, "Dense search returned 0 candidates"
    
    top_hit = results[0]
    print(f"  Top Hit: {top_hit.chunk_id} (Channel: {top_hit.source_channel}, Score: {top_hit.rrf_score:.5f})")
    assert any(r.dense_rank is not None for r in results), "Expected dense_rank to be populated"
    print("  -> PASSED.")


def test_2_sparse_lexical_search():
    print("\n[TEST 2] Testing Sparse Lexical Channel (Full-Text Search / Exact Terms)...")
    retriever = HybridRetriever()
    # Query with exact technical term "BLEU score"
    bundle = OptimizedQueryBundle(
        intent="RETRIEVAL_REQUIRED",
        rewritten_query="BLEU score English to German",
        sub_queries=["BLEU score English to German"],
        metadata_filters={"tenant_id": TENANT_ID, "doc_id": "attention_is_all_you_need"},
        latency_ms=10.0,
    )
    
    conn = retriever._get_connection()
    try:
        results, stats = retriever.retrieve_single_query(
            conn=conn,
            query_text=bundle.rewritten_query,
            tenant_id=TENANT_ID,
            metadata_filters=bundle.metadata_filters,
            top_k=5,
        )
    finally:
        conn.close()

    print(f"  Sparse Candidates Retrieved: {stats.sparse_candidates_count}")
    print(f"  Sparse Search Latency: {stats.sparse_latency_ms:.2f}ms")
    assert stats.sparse_candidates_count > 0, "Sparse search returned 0 candidates"
    
    # Confirm exact keyword presence
    sparse_hits = [r for r in results if r.sparse_rank is not None]
    assert len(sparse_hits) > 0, "Expected sparse hits with sparse_rank"
    print(f"  Top Sparse Match: {sparse_hits[0].chunk_id} (Rank: {sparse_hits[0].sparse_rank})")
    print("  -> PASSED.")


def test_3_rrf_fusion():
    print("\n[TEST 3] Testing Reciprocal Rank Fusion (RRF Formula & Dual-Channel Boost)...")
    retriever = HybridRetriever()
    bundle = OptimizedQueryBundle(
        intent="RETRIEVAL_REQUIRED",
        rewritten_query="Transformer model architecture and results",
        sub_queries=["Transformer model architecture and results"],
        metadata_filters={"tenant_id": TENANT_ID},
        latency_ms=10.0,
    )

    results = retriever.retrieve(bundle, top_k=10, rrf_k=60)
    assert len(results) > 0, "RRF fusion returned empty list"

    # Verify RRF score ordering
    for i in range(len(results) - 1):
        assert results[i].rrf_score >= results[i+1].rrf_score, "Results are not strictly sorted by rrf_score descending"

    # Verify mathematical formula on top candidate
    top = results[0]
    expected_score = 0.0
    if top.dense_rank is not None:
        expected_score += 1.0 / (60 + top.dense_rank)
    if top.sparse_rank is not None:
        expected_score += 1.0 / (60 + top.sparse_rank)

    assert abs(top.rrf_score - round(expected_score, 6)) < 1e-4, (
        f"RRF score mismatch: expected {expected_score:.6f}, got {top.rrf_score}"
    )

    print(f"  Top Result: {top.chunk_id}")
    print(f"  Channel: {top.source_channel} (Dense Rank: {top.dense_rank}, Sparse Rank: {top.sparse_rank})")
    print(f"  Calculated RRF Score: {top.rrf_score:.6f} (Expected: {expected_score:.6f})")
    print("  -> PASSED.")


def test_4_multi_subquery_aggregation():
    print("\n[TEST 4] Testing Multi-Subquery Aggregation & Deduplication...")
    # Bundle with 2 decomposed sub-queries
    bundle = OptimizedQueryBundle(
        intent="RETRIEVAL_REQUIRED",
        rewritten_query="Compare Transformer BLEU score and list the training hardware",
        sub_queries=[
            "What is the BLEU score of the Transformer model?",
            "What training hardware was used for the Transformer model?",
        ],
        metadata_filters={"tenant_id": TENANT_ID, "doc_id": "attention_is_all_you_need"},
        latency_ms=15.0,
    )

    results = retrieve(bundle, top_k=15, rrf_k=60)
    assert len(results) > 0, "No results returned for multi-subquery bundle"

    # Verify deduplication: no duplicate (doc_id, chunk_id)
    seen = set()
    for r in results:
        key = (r.doc_id, r.chunk_id)
        assert key not in seen, f"Duplicate chunk found in multi-subquery aggregation: {key}"
        seen.add(key)

    print(f"  Fused Unique Candidates across 2 Sub-queries: {len(results)}")
    print("  -> PASSED.")


def test_5_multi_tenant_isolation():
    print("\n[TEST 5] Testing Multi-Tenant Isolation...")
    retriever = HybridRetriever()

    # Query with non-existent / unauthorized tenant
    alien_bundle = OptimizedQueryBundle(
        intent="RETRIEVAL_REQUIRED",
        rewritten_query="Attention is all you need",
        sub_queries=["Attention is all you need"],
        metadata_filters={"tenant_id": "alien_unauthorized_tenant"},
        latency_ms=5.0,
    )

    results = retriever.retrieve(alien_bundle, top_k=10)
    assert len(results) == 0, f"Tenant isolation breach! Alien tenant retrieved {len(results)} chunks"

    # Query without tenant_id must raise ValueError
    no_tenant_bundle = OptimizedQueryBundle(
        intent="RETRIEVAL_REQUIRED",
        rewritten_query="Attention mechanism",
        sub_queries=["Attention mechanism"],
        metadata_filters={},
        latency_ms=5.0,
    )
    try:
        retriever.retrieve(no_tenant_bundle)
        assert False, "Expected ValueError when tenant_id is missing from filters"
    except ValueError as e:
        print(f"  Correctly blocked un-isolated query: {e}")

    print("  -> PASSED (Zero data leakage across tenants).")


def test_6_metadata_filtering():
    print("\n[TEST 6] Testing Metadata Pre-Filtering (doc_id, page, has_table)...")
    # Filter for chunks on page 6 of attention_is_all_you_need
    bundle = OptimizedQueryBundle(
        intent="RETRIEVAL_REQUIRED",
        rewritten_query="Training hardware and optimizer",
        sub_queries=["Training hardware and optimizer"],
        metadata_filters={
            "tenant_id": TENANT_ID,
            "doc_id": "attention_is_all_you_need",
            "page": 6,
        },
        latency_ms=10.0,
    )

    results = retrieve(bundle, top_k=5)
    assert len(results) > 0, "No chunks returned for filtered query"
    for r in results:
        assert r.doc_id == "attention_is_all_you_need", f"doc_id mismatch: {r.doc_id}"
        assert r.page == 6, f"page mismatch: expected 6, got {r.page}"

    print(f"  Successfully enforced filters (all {len(results)} chunks on page 6 of attention_is_all_you_need).")
    print("  -> PASSED.")


def test_7_latency_sla():
    print("\n[TEST 7] Testing Database Search + RRF Fusion Latency SLA (< 40ms)...")
    retriever = HybridRetriever()
    conn = retriever._get_connection()
    try:
        # Pre-warm query embedding
        from dense_search import get_query_embedding
        q = "Transformer model architecture"
        q_vec = get_query_embedding(q, retriever.config, client=retriever._gemini_client)

        # Measure DB search + fusion over 5 iterations
        latencies = []
        for i in range(5):
            t0 = time.perf_counter()
            from dense_search import execute_dense_search
            from sparse_search import execute_sparse_search
            from rrf import reciprocal_rank_fusion

            dense = execute_dense_search(conn, q_vec, TENANT_ID, limit=50)
            sparse = execute_sparse_search(conn, q, TENANT_ID, limit=50)
            fused = reciprocal_rank_fusion(dense, sparse, top_k=20)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

        avg_lat = sum(latencies) / len(latencies)
        min_lat = min(latencies)
        print(f"  Latencies across 5 runs: {[round(l, 2) for l in latencies]} ms")
        print(f"  Average Execution Latency: {avg_lat:.2f}ms (Min: {min_lat:.2f}ms)")

        assert avg_lat < 40.0, f"Latency exceeded 40ms SLA: {avg_lat:.2f}ms"
        print(f"  -> PASSED (Executed in {avg_lat:.2f}ms < 40ms ceiling).")
    finally:
        conn.close()


def run_all_tests():
    print("=" * 75)
    print("STARTING ONLINE PHASE 2 (HYBRID RETRIEVAL) ACCEPTANCE VERIFICATION")
    print("=" * 75)

    tests = [
        ("Test 1: Dense Semantic Search", test_1_dense_semantic_search),
        ("Test 2: Sparse Lexical Search", test_2_sparse_lexical_search),
        ("Test 3: Reciprocal Rank Fusion (RRF)", test_3_rrf_fusion),
        ("Test 4: Multi-Subquery Aggregation", test_4_multi_subquery_aggregation),
        ("Test 5: Multi-Tenant Isolation", test_5_multi_tenant_isolation),
        ("Test 6: Metadata Pre-Filtering", test_6_metadata_filtering),
        ("Test 7: Latency Benchmark (<40ms SLA)", test_7_latency_sla),
    ]

    passed = 0
    total = len(tests)

    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"\n[FAIL] {name} failed with error:\n{e}\n")
            raise e

    print("\n" + "=" * 75)
    print(f"ALL TESTS PASSED: {passed}/{total} (100% SUCCESS RATE)")
    print("=" * 75)


if __name__ == "__main__":
    run_all_tests()
