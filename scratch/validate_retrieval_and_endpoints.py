import asyncio
import os
import sys
import time
from pathlib import Path
import psycopg2
import httpx
from psycopg2.extras import RealDictCursor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(str(PROJECT_ROOT))

import dotenv
dotenv.load_dotenv(".env")
dotenv.load_dotenv("offline/.env")

from online.auth import create_access_token, Role
from web.app import app

TEST_QUESTIONS = [
    {
        "id": 1,
        "query": "How many Kubernetes worker nodes does the Zenith Platform execute across?",
        "expected_fact": "16",
        "expected_section": "System Overview",
        "is_supported": True,
    },
    {
        "id": 2,
        "query": "Which AWS regions are used for deployment of the Zenith Platform?",
        "expected_fact": "us-east-1",
        "expected_section": "System Overview",
        "is_supported": True,
    },
    {
        "id": 3,
        "query": "How is data isolation enforced between tenants in the database?",
        "expected_fact": "Row-Level Security",
        "expected_section": "System Overview",
        "is_supported": True,
    },
    {
        "id": 4,
        "query": "How frequently are tenant credentials and API tokens rotated automatically?",
        "expected_fact": "90 days",
        "expected_section": "System Overview",
        "is_supported": True,
    },
    {
        "id": 5,
        "query": "What vector dimension and embedding model are used for vector indexing?",
        "expected_fact": "768",
        "expected_section": "Vector Indexing and Semantic Caching",
        "is_supported": True,
    },
    {
        "id": 6,
        "query": "What indexing parameters (m and ef_construction) are used for HNSW in the vector store?",
        "expected_fact": "16",
        "expected_section": "Vector Indexing and Semantic Caching",
        "is_supported": True,
    },
    {
        "id": 7,
        "query": "What is the average cache hit ratio and TTL achieved by semantic query caching?",
        "expected_fact": "68.4%",
        "expected_section": "Vector Indexing and Semantic Caching",
        "is_supported": True,
    },
    {
        "id": 8,
        "query": "Which cross-encoder reranker model is used and what is the admission threshold?",
        "expected_fact": "FlashRank",
        "expected_section": "Vector Indexing and Semantic Caching",
        "is_supported": True,
    },
    {
        "id": 9,
        "query": "What encryption standards are enforced in transit and for tenant documents at rest?",
        "expected_fact": "TLS 1.3",
        "expected_section": "Security and Compliance Policies",
        "is_supported": True,
    },
    {
        "id": 10,
        "query": "What are the disaster recovery Recovery Time Objective (RTO) and Recovery Point Objective (RPO)?",
        "expected_fact": "15 minutes",
        "expected_section": "Security and Compliance Policies",
        "is_supported": True,
    },
    # Unsupported / Out-of-Corpus questions (Grounded Refusal verification)
    {
        "id": 11,
        "query": "What is the recipe for making double chocolate chip cookies?",
        "expected_fact": None,
        "expected_section": None,
        "is_supported": False,
    },
    {
        "id": 12,
        "query": "Who won the FIFA Football World Cup in 1994 and what was the score?",
        "expected_fact": None,
        "expected_section": None,
        "is_supported": False,
    },
]

async def run_validation_suite():
    print("=" * 70)
    print("STARTING PROMPT 6 END-TO-END RAG VALIDATION SUITE")
    print("=" * 70)

    token = create_access_token(
        user_id="e2e_validator",
        tenant_id="nepal_ai_corp",
        role=Role.PLATFORM_ADMIN,
    )
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=120.0) as client:
        
        # -------------------------------------------------------------
        # CHECK 2 & 3: RETRIEVAL QUALITY, GROUNDING, AND CITATIONS
        # -------------------------------------------------------------
        print("\n" + "=" * 60)
        print("CHECK 2 & 3: RETRIEVAL QUALITY & GROUNDED CITATIONS (12 QUESTIONS)")
        print("=" * 60)

        results = []
        for item in TEST_QUESTIONS:
            qid = item["id"]
            qtext = item["query"]
            is_supp = item["is_supported"]
            print(f"\n[Q{qid}] '{qtext}' (Expected supported: {is_supp})")

            payload = {
                "query": qtext,
                "tenant_id": "nepal_ai_corp",
            }
            resp = await client.post("/api/phase10/query", headers=headers, json=payload)
            assert resp.status_code == 200, f"Query endpoint returned {resp.status_code}: {resp.text}"
            data = resp.json()

            answer = data.get("answer", "")
            is_refusal = data.get("is_refusal", False)
            citations = data.get("citations", [])
            retrieved = data.get("retrieved_chunks", [])
            telemetry = data.get("telemetry", {})
            eval_data = data.get("evaluation", {})

            print(f"  -> Refusal: {is_refusal}")
            print(f"  -> Answer snippet: {answer[:140]}...")
            print(f"  -> Citations count: {len(citations)}")
            print(f"  -> Retrieved chunks count: {len(retrieved)}")
            print(f"  -> Rerank latency: {telemetry.get('rerank_latency_ms', 0)}ms, Total latency: {telemetry.get('total_latency_ms', 0)}ms")

            if is_supp:
                # 1. Answer must NOT be refusal
                assert not is_refusal, f"Expected grounded answer for Q{qid}, got refusal: {answer}"
                # 2. Answer must contain expected fact
                exp = item["expected_fact"]
                assert exp.lower() in answer.lower(), f"Expected fact '{exp}' not found in answer: '{answer}'"
                # 3. Citations must be present and verified
                assert len(citations) > 0, f"Expected citations for factual answer Q{qid}, got 0"
                for cit in citations:
                    ev_id = cit.get("evidence_id")
                    doc_name = cit.get("doc_name") or cit.get("document_name")
                    page = cit.get("page")
                    sec = cit.get("section")
                    excerpt = cit.get("quoted_excerpt") or cit.get("quoted_snippet") or ""
                    is_ver = cit.get("is_verified") or cit.get("verification_state") == "verified"
                    print(f"     * Citation {ev_id}: doc='{doc_name}', page={page}, sec='{sec}', verified={is_ver}")
                    print(f"       Excerpt: \"{excerpt[:90]}...\"")
                    assert page == 1, f"Expected page 1 for single-page doc, got {page}"
                    assert is_ver is True, f"Citation {ev_id} was not verified!"
                    assert len(excerpt) > 10, f"Citation excerpt too short: '{excerpt}'"
                print(f"  [OK] Q{qid} Grounded & Verified with {len(citations)} citations!")
            else:
                # Out of corpus: must be grounded refusal!
                assert is_refusal is True, f"Expected refusal for unsupported question Q{qid}, but got answer: {answer}"
                assert "cannot find sufficient factual information" in answer or "security guidelines" in answer or "refusal" in str(data.get("response_class", "")) or "cannot" in answer.lower(), f"Unexpected refusal text: {answer}"
                print(f"  [OK] Q{qid} Correctly Refused unsupported query!")

            results.append({
                "id": qid,
                "supported": is_supp,
                "refusal": is_refusal,
                "citations": len(citations),
                "chunks": len(retrieved),
                "latency_ms": telemetry.get("total_latency_ms", 0),
            })

        # -------------------------------------------------------------
        # CHECK 4: ENDPOINT BEHAVIOR (CANONICAL QUERY, STREAM, FALLBACK)
        # -------------------------------------------------------------
        print("\n" + "=" * 60)
        print("CHECK 4: ENDPOINT BEHAVIOR VALIDATION")
        print("=" * 60)

        # 4.1 Canonical Schema Validation
        print("\n[4.1] Testing canonical response schema on /api/phase10/query...")
        q_resp = await client.post("/api/phase10/query", headers=headers, json={"query": "What is the HNSW index configuration?", "tenant_id": "nepal_ai_corp"})
        assert q_resp.status_code == 200
        q_data = q_resp.json()
        required_fields = ["answer", "citations", "retrieved_chunks", "grounding", "telemetry", "evaluation", "is_refusal", "tenant_id"]
        for f in required_fields:
            assert f in q_data, f"Missing required canonical field '{f}' in /api/phase10/query"
        print("[OK] Canonical schema fully conformant on /api/phase10/query")

        # 4.2 Stream Protocol Validation
        print("\n[4.2] Testing SSE event protocol on /api/phase10/stream...")
        stream_resp = await client.post("/api/phase10/stream", headers=headers, json={"query": "What is the HNSW index configuration?", "tenant_id": "nepal_ai_corp"})
        assert stream_resp.status_code == 200
        body = stream_resp.text
        
        has_status = "event: status" in body
        has_token = "event: token" in body
        has_done = "event: done" in body
        print(f"  -> event: status: {has_status}")
        print(f"  -> event: token: {has_token}")
        print(f"  -> event: done: {has_done}")
        assert has_status, "Missing 'event: status' in stream"
        assert has_token, "Missing 'event: token' in stream"
        assert has_done, "Missing 'event: done' in stream"
        print("[OK] SSE stream emits valid status, token, and done events!")

        # 4.3 Request Slot & Semaphore Safety under Disconnect / Abort
        print("\n[4.3] Testing disconnect safety (no stuck request slots)...")
        from online.phase10.api import _REQUEST_SEMAPHORE, _ACTIVE_REQUESTS, _WAITING_REQUESTS
        initial_val = _REQUEST_SEMAPHORE._value
        initial_active = _ACTIVE_REQUESTS
        initial_waiting = _WAITING_REQUESTS
        print(f"Initial semaphore value: {initial_val}, active: {initial_active}, waiting: {initial_waiting}")

        # Simulate a quick aborted stream request
        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=0.15) as quick_client:
                await quick_client.post("/api/phase10/stream", headers=headers, json={"query": "Quick abort test", "tenant_id": "nepal_ai_corp"})
        except (httpx.TimeoutException, httpx.RequestError):
            pass

        # Allow any teardown tasks to finalize
        await asyncio.sleep(0.5)

        post_val = _REQUEST_SEMAPHORE._value
        post_active = _ACTIVE_REQUESTS
        post_waiting = _WAITING_REQUESTS
        print(f"Post-abort semaphore value: {post_val}, active: {post_active}, waiting: {post_waiting}")
        assert post_val == initial_val, f"Semaphore slot leaked! Was {initial_val}, now {post_val}"
        assert post_active == initial_active, f"Active request count leaked! Was {initial_active}, now {post_active}"
        print("[OK] Zero request slot or semaphore leaks on disconnect/timeout!")

        # -------------------------------------------------------------
        # CHECK 5: FRONTEND CLEANLINESS & MARKDOWN RENDERING
        # -------------------------------------------------------------
        print("\n" + "=" * 60)
        print("CHECK 5: FRONTEND CLEANLINESS & CITATION PRESERVATION")
        print("=" * 60)

        # Inspect web/client.html contents
        client_html = Path("web/client.html").read_text(encoding="utf-8")
        assert "renderClientMarkdown" in client_html
        assert "highlightEvidence" in client_html
        assert "AbortController" in client_html
        assert "stripCitations" not in client_html or "stripCitations(this.displayed)" not in client_html, "stripCitations is still destroying user citations!"
        print("[OK] web/client.html preserves citations and provides interactive source card linking.")

    print("\n" + "=" * 70)
    print("ALL VALIDATION SUITE CHECKS COMPLETED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    asyncio.run(run_validation_suite())
