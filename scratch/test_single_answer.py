import sys, os
sys.path.insert(0, os.path.abspath("."))
from online.phase10.pipeline import RAGSession

session = RAGSession(tenant_id="nepal_ai_corp", session_id=None)
queries = [
    "What are the Kubernetes worker nodes and regions for the Zenith Platform, and how is data isolation enforced?",
    "What is the disaster recovery RTO and RPO for Zenith Platform, and what encryption standard is used at rest?"
]

for query in queries:
    print("\n" + "="*70)
    print("QUERY:", query)
    resp = session.chat(query, bypass_cache=True)
    print(f"LATENCY: {resp.telemetry.total_latency_ms:.2f}ms | IS_REFUSAL: {resp.is_refusal}")
    print("ADMITTED CHUNKS COUNT:", len(resp.retrieved_chunks))
    for idx, c in enumerate(resp.retrieved_chunks):
        print(f" Chunk {idx+1}: {c.get('chunk_id')} | Page {c.get('page')} | Score: {c.get('score')}")
    print("\nANSWER:\n", resp.answer)
    print("\nCITATIONS:")
    for c in resp.citations:
        print(f" - {getattr(c, 'doc_name', '')} (Page {getattr(c, 'page', '')}): \"{getattr(c, 'quoted_snippet', '')}\"")
    if resp.evaluation:
        print(f"\nTRIAD SCORECARD: Faithfulness={resp.evaluation.faithfulness_score}, "
              f"AnswerRel={resp.evaluation.answer_relevance_score}, "
              f"ContextRel={resp.evaluation.context_relevance_score}, "
              f"QualityState={resp.evaluation.quality_state}")
    print("="*70)
