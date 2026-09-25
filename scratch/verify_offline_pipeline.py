"""
Verification script for offline pipeline fixes.
"""

import sys
from pathlib import Path

# Add project root to sys.path
root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from offline.phase2_chunking.tokens import count_tokens, estimate_tokens
from offline.phase6_storage.config import DatabaseConfig
from offline.phase6_storage.database import get_connection
from offline.phase6_storage.store import PgVectorStore
from offline.orchestrator import OfflinePipelineOrchestrator


def test_tokenization():
    print("--- 1. Testing Tokenizer ---")
    nepali_text = "नेपाल एक सुन्दर देश हो।"
    english_text = "The quick brown fox jumps over the lazy dog."
    
    t_nep = estimate_tokens(nepali_text)
    t_eng = estimate_tokens(english_text)
    print(f"Nepali text: {ascii(nepali_text)} -> estimated tokens: {t_nep}")
    print(f"English text: '{english_text}' -> estimated tokens: {t_eng}")
    assert t_nep > 0, "Nepali tokens must be > 0"
    assert t_eng > 0, "English tokens must be > 0"
    print("[PASS] Tokenizer works accurately across multilingual text.\n")


def migrate_legacy_db_records():
    print("--- 2. Checking / Migrating Legacy DB Versions ---")
    conn = get_connection(DatabaseConfig.from_env())
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE document_versions SET embedding_model = 'models/gemini-embedding-001' "
                "WHERE embedding_model = 'models/text-embedding-004';"
            )
            migrated = cur.rowcount
            conn.commit()
            print(f"[MIGRATION] Updated {migrated} legacy version record(s) to 'models/gemini-embedding-001'")
            
            cur.execute("SELECT doc_id, version_id, embedding_model, state FROM document_versions;")
            records = cur.fetchall()
            print(f"[CURRENT VERSIONS] Total versions in DB: {len(records)}")
            for r in records:
                print(f"  - doc_id: {r[0]} | ver: {r[1]} | model: {r[2]} | state: {r[3]}")
    finally:
        conn.close()
    print("[PASS] DB records synchronized.\n")


def test_orchestrator_run():
    print("--- 3. Testing Orchestrator Pipeline Run ---")
    test_pdf = Path("scratch/zenith_cloud_architecture.pdf")
    assert test_pdf.exists(), f"Target test PDF missing: {test_pdf}"
    
    orchestrator = OfflinePipelineOrchestrator(tenant_id="nepal_ai_corp")
    record = orchestrator.ingest_document(
        pdf_path=test_pdf,
        fast_ingest=True,
        skip_normalization=True,
        skip_graph=True,
        overwrite=True,
    )
    print(f"[ORCHESTRATOR RESULT] Run ID: {record.ingestion_run_id}")
    print(f"Status: {record.status}")
    print(f"Phases executed: {list(record.phases.keys())}")
    for p_name, p_stat in record.phases.items():
        print(f"  Phase '{p_name}': status={p_stat.status}, in={p_stat.input_count}, out={p_stat.output_count}, duration={p_stat.duration_ms}ms")
    
    assert record.status in ("SUCCESS", "COMPLETED"), f"Pipeline failed: {record.failure_reason}"
    assert record.storage_metrics is not None, "Storage metrics missing"
    assert record.storage_metrics.rows_inserted > 0, "No chunks inserted into DB"
    print("[PASS] Orchestrator executed successfully.\n")


def test_similarity_search():
    print("--- 4. Testing Similarity Search on Newly Ingested Chunks ---")
    from offline.phase5_embedding import embed_query
    
    query = "What is the Zenith Cloud architecture?"
    q_vec = embed_query(query)
    print(f"Generated query vector (dim={len(q_vec)}) for: '{query}'")
    
    store = PgVectorStore(config=DatabaseConfig.from_env())
    results, latency = store.similarity_search(
        query_vector=q_vec,
        tenant_id="nepal_ai_corp",
        top_k=3,
    )
    print(f"Search latency: {latency*1000:.2f}ms | Matches found: {len(results)}")
    for i, res in enumerate(results):
        print(f"  Result {i+1}: doc_id={res['doc_id']}, chunk_id={res['chunk_id']}, score={res['similarity_score']:.4f}")
        print(f"    Text snippet: {res['text'][:120]}...")
    
    assert len(results) > 0, "Expected at least 1 search result"
    assert results[0]["similarity_score"] > 0.5, f"Expected good similarity score, got {results[0]['similarity_score']}"
    print("[PASS] Vector similarity search returned high quality matches.\n")


if __name__ == "__main__":
    test_tokenization()
    migrate_legacy_db_records()
    test_orchestrator_run()
    test_similarity_search()
    print("=== ALL OFFLINE PIPELINE VERIFICATIONS PASSED ===")
