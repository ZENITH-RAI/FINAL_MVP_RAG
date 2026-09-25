import os
import sys
import json
import logging
import time

# Configure clean logging
logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")

# Add project root to sys.path
sys.path.insert(0, os.path.abspath("."))

from online.phase10.pipeline import RAGSession
from online.phase8_retrieval.dense_search import execute_dense_search, get_query_embedding
from online.phase8_retrieval.sparse_search import execute_sparse_search
from online.phase8_retrieval.rrf import compute_adaptive_weights, reciprocal_rank_fusion
from online.phase8_retrieval.config import RetrievalConfig
from online.cache.semantic_cache import SemanticCacheManager
import psycopg2

TEST_QUERIES = [
    (1, "How much hydropower capacity was added to Nepal's grid in H1FY26, compared with H1FY25?"),
    (2, "How much hydropower capacity was added to the grid in H1FY26?"),
    (3, "How much capacity was added in H1FY25?"),
    (4, "What was the increase in hydropower capacity between H1FY25 and H1FY26?"),
    (5, "What was Nepal's agricultural growth in H1FY26?"),
    (6, "What was Nepal's overall economic growth in H1FY26?"),
    (7, "What was the total revenue of Tesla in the third quarter of 2024?"),
]

def run_single_test(test_num: int, query: str, bypass_cache: bool = True):
    print("\n" + "="*80)
    print(f"TEST {test_num}: {query}")
    print("="*80)

    # 1. Semantic Cache check
    cache = SemanticCacheManager()
    lookup_res = cache.lookup(query=query, tenant_id="nepal_ai_corp", bypass_cache=bypass_cache)
    cache_hit = (lookup_res is not None)
    cache_bypassed = bypass_cache

    session = RAGSession(
        tenant_id="nepal_ai_corp",
        session_id=None,
    )

    # 2. Query Optimizer step
    opt_bundle = session._p7.optimize_query(user_query=query, tenant_id="nepal_ai_corp")
    opt_status = "SUCCESS" if getattr(session._p7, "last_source", "llm") != "fallback" else "FALLBACK"

    # 3. Dense search
    ret_config = RetrievalConfig()
    conn = psycopg2.connect(
        host=ret_config.db_host,
        port=ret_config.db_port,
        user=ret_config.db_user,
        password=ret_config.db_password,
        dbname=ret_config.db_name,
    )
    try:
        from pgvector.psycopg2 import register_vector
        register_vector(conn)
    except Exception:
        pass

    q_vec = get_query_embedding(query, config=ret_config)
    dense_results = execute_dense_search(conn=conn, query_vector=q_vec, tenant_id="nepal_ai_corp", limit=10, config=ret_config)

    # 4. Sparse search
    sparse_results = execute_sparse_search(conn=conn, query_text=query, tenant_id="nepal_ai_corp", limit=10, config=ret_config)

    # 5. RRF Fusion
    is_sparse_fb = bool(sparse_results and all(c.get("is_fallback", False) for c in sparse_results))
    dw, sw, gw = compute_adaptive_weights(query, is_sparse_fallback=is_sparse_fb)
    fused = reciprocal_rank_fusion(dense_results=dense_results, sparse_results=sparse_results, dense_weight=dw, sparse_weight=sw)

    # 6. Pipeline chat (end-to-end with reranker, context assembly, & generation)
    resp = session.chat(message=query, bypass_cache=bypass_cache)
    tel = resp.telemetry

    reranker_status = "SUCCESS" if tel.reranker_status == "executed" and not tel.reranker_fallback_used else "FALLBACK"

    # =========================================================================
    # EXACT REQUIRED RETRIEVAL DEBUG OUTPUT FORMAT
    # =========================================================================
    print(f"\nQUERY:\n{query}")
    print(f"\nCACHE:\n{'HIT' if cache_hit else 'MISS'}")
    print(f"CACHE BYPASSED: {'YES' if cache_bypassed else 'NO'}")
    print(f"\nOPTIMIZER:\n{opt_status}")

    print("\nDENSE RESULTS:")
    for idx, d in enumerate(dense_results[:3], start=1):
        print(f"{idx}. {d['chunk_id']} | {d.get('dense_score'):.4f} | page {d.get('page')}")

    print("\nSPARSE RESULTS:")
    if sparse_results:
        for idx, s in enumerate(sparse_results[:3], start=1):
            fb_tag = " (fallback)" if s.get("is_fallback") else ""
            print(f"{idx}. {s['chunk_id']} | {s.get('sparse_score'):.4f} | page {s.get('page')}{fb_tag}")
    else:
        print("None")

    print("\nRRF RESULTS:")
    for idx, f in enumerate(fused[:3], start=1):
        print(f"{idx}. {f.chunk_id} | {f.rrf_score:.6f}")

    print(f"\nRERANKER:\n{reranker_status}")

    print("\nFINAL CONTEXT:")
    admitted = getattr(resp, "retrieved_chunks", None) or []
    if admitted:
        for idx, ac in enumerate(admitted[:3], start=1):
            chunk_id = ac.get("chunk_id") if isinstance(ac, dict) else getattr(ac, "chunk_id", "")
            page = ac.get("page") if isinstance(ac, dict) else getattr(ac, "page", "")
            doc = ac.get("doc_name") if isinstance(ac, dict) else getattr(ac, "doc_name", "")
            txt = ac.get("text") if isinstance(ac, dict) else getattr(ac, "text", "")
            txt_snippet = txt[:200].replace("\n", " ").strip()
            print(f"[{chunk_id} | Page {page} | Doc: {doc}]: {txt_snippet}...")
    else:
        print("No context chunks admitted.")

    print(f"\nFINAL ANSWER:\n{resp.answer}")

    print("\nCITATIONS:")
    if resp.citations:
        for c in resp.citations:
            if hasattr(c, "doc_name"):
                print(f"- {c.doc_name} (Page {c.page}, Chunk: {c.chunk_id}): \"{c.quoted_snippet}\"")
            elif isinstance(c, dict):
                print(f"- {c.get('doc_name')} (Page {c.get('page')}, Chunk: {c.get('chunk_id')}): \"{c.get('quoted_snippet')}\"")
            else:
                print(f"- {c}")
    else:
        print("None")

    conn.close()
    return resp

def main():
    results = {}
    for test_num, query in TEST_QUERIES:
        try:
            resp = run_single_test(test_num, query, bypass_cache=True)
            results[test_num] = {
                "query": query,
                "status": "PASS",
                "answer": resp.answer[:200],
                "citations_count": len(resp.citations),
                "is_refusal": resp.is_refusal,
            }
        except Exception as e:
            print(f"\n[ERROR in Test {test_num}]: {e}")
            results[test_num] = {
                "query": query,
                "status": f"FAIL: {e}",
            }
        # Brief pause between queries to respect free-tier rate limits
        time.sleep(2)

    print("\n" + "="*80)
    print("ALL 7 TESTS COMPLETED SUMMARY:")
    print("="*80)
    for t_num, res in results.items():
        print(f"Test {t_num}: {res.get('status')} | {res.get('query')[:50]}...")

if __name__ == "__main__":
    main()
