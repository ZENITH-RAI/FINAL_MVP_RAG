"""
Comprehensive Acceptance Verification Suite for Online Phase 3:
Cross-Encoder Reranking & Dynamic Context Token Budgeting.

Tests:
1. Cross-Encoder Scoring Accuracy (Semantic alignment and distractor demotion)
2. Confidence Score Cutoff (Anti-hallucination guard and has_sufficient_context flag)
3. Strict Token Budget Enforcement (Greedy budget packing and zero budget overrun)
4. Zero-Latency Token Accounting (Pre-computed metadata token_count verification)
5. Structured Markdown Context Formatting (Source, Page, Section citation anchors)
6. End-to-End Pipeline Integration (Phase 7 -> Phase 8 -> Phase 9)
7. Latency Benchmark (< 80ms local CPU cross-encoder execution)
"""

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

curr_dir = Path(__file__).resolve().parent
phase7_dir = curr_dir.parent / "phase7(queryoptimization)"
phase8_dir = curr_dir.parent / "phase8(hybridretrieval)"

# Ensure current phase9 directory has highest import precedence
sys.path.insert(0, str(curr_dir))

from config import RerankerConfig
from engine import rerank_and_assemble, get_default_engine
from schemas import ContextAssemblyBundle, RerankedChunk

# Dynamically import Phase 8 schemas and retriever
import importlib.util
def _load_module_from_path(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

p8_schemas = _load_module_from_path("p8_schemas", phase8_dir / "schemas.py")
HybridSearchResult = p8_schemas.HybridSearchResult


def _create_mock_candidate(
    chunk_id: str,
    doc_id: str,
    text: str,
    page: int = 1,
    section: str = "Overview",
    token_count: int = 100,
    dense_rank: int = 1,
    sparse_rank: int = 1,
) -> Any:
    """Helper to generate mock HybridSearchResult instances."""
    return HybridSearchResult(
        chunk_id=chunk_id,
        doc_id=doc_id,
        chunk_index=0,
        page=page,
        section=section,
        text=text,
        metadata={"token_count": token_count, "doc_id": doc_id, "page": page},
        dense_rank=dense_rank,
        sparse_rank=sparse_rank,
        dense_score=0.85,
        sparse_score=0.15,
        rrf_score=0.03,
        source_channel="hybrid",
    )


def test_1_cross_encoder_scoring():
    print("\n[TEST 1] Testing Cross-Encoder Scoring Accuracy...")
    query = "How does multi-head self-attention work in the Transformer architecture?"
    
    cand_relevant = _create_mock_candidate(
        chunk_id="chunk_attention_01",
        doc_id="attention_is_all_you_need",
        text="Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions.",
        page=4,
        section="Multi-Head Attention",
        token_count=35,
    )
    cand_distractor = _create_mock_candidate(
        chunk_id="chunk_recipe_99",
        doc_id="italian_cookbook",
        text="To bake the perfect pizza, preheat the oven to 450 degrees Fahrenheit and let the dough rest for 2 hours.",
        page=12,
        section="Pizza Dough",
        token_count=40,
    )
    cand_marginal = _create_mock_candidate(
        chunk_id="chunk_hardware_05",
        doc_id="attention_is_all_you_need",
        text="We trained on 8 NVIDIA P100 GPUs for 3.5 days for base models and 12 hours per step.",
        page=6,
        section="Hardware and Schedule",
        token_count=30,
    )

    bundle = rerank_and_assemble(query=query, candidates=[cand_distractor, cand_relevant, cand_marginal])
    
    assert len(bundle.reranked_chunks) > 0, "No chunks admitted"
    top_chunk = bundle.reranked_chunks[0]
    print(f"  Top Reranked Chunk: {top_chunk.chunk_id}")
    print(f"  Top Chunk Score: {top_chunk.rerank_score:.4f}")
    print(f"  Top Chunk Text: {top_chunk.text[:60]}...")
    
    assert top_chunk.chunk_id == "chunk_attention_01", "Relevant attention chunk was not ranked #1!"
    assert top_chunk.rerank_score > 0.50, f"Expected top score > 0.50, got {top_chunk.rerank_score}"
    
    # Confirm distractor was either dropped or scored near zero
    for chk in bundle.reranked_chunks:
        if chk.chunk_id == "chunk_recipe_99":
            assert chk.rerank_score < 0.05, f"Distractor scored unexpectedly high: {chk.rerank_score}"
            
    print("  -> PASSED.")


def test_2_confidence_cutoff_anti_hallucination():
    print("\n[TEST 2] Testing Confidence Cutoff (Anti-Hallucination Guard)...")
    # Irrelevant query against Transformer chunks
    query = "What are the key ingredients for making sourdough bread?"
    
    candidates = [
        _create_mock_candidate("c1", "doc1", "The Transformer uses stacked self-attention and point-wise, fully connected layers.", token_count=20),
        _create_mock_candidate("c2", "doc1", "Positional encodings have the same dimension as the embeddings.", token_count=18),
    ]

    bundle = rerank_and_assemble(
        query=query,
        candidates=candidates,
        score_threshold=0.20,
    )

    print(f"  Has Sufficient Context: {bundle.has_sufficient_context}")
    print(f"  Admitted Chunks: {len(bundle.reranked_chunks)}")
    print(f"  Total Tokens Used: {bundle.total_tokens_used}")
    print(f"  Assembled Context Length: {len(bundle.assembled_context)}")

    assert bundle.has_sufficient_context is False, "Expected has_sufficient_context == False for irrelevant query"
    assert len(bundle.reranked_chunks) == 0, f"Expected 0 admitted chunks, got {len(bundle.reranked_chunks)}"
    assert bundle.assembled_context == "", "Expected empty assembled context"
    assert bundle.total_tokens_used == 0, f"Expected 0 tokens used, got {bundle.total_tokens_used}"
    print("  -> PASSED (Zero hallucination risk).")


def test_3_strict_token_budget_packing():
    print("\n[TEST 3] Testing Strict Token Budget Enforcement...")
    query = "Deep learning architecture"
    
    # 5 candidates with 200 tokens each = 1000 tokens total
    candidates = [
        _create_mock_candidate(f"c_{i}", "doc1", f"Deep learning neural network layer description {i} " * 15, token_count=200)
        for i in range(1, 6)
    ]

    # Budget strictly capped at 450 tokens -> Can only fit 2 chunks (200 + 200 = 400 <= 450)
    max_budget = 450
    bundle = rerank_and_assemble(
        query=query,
        candidates=candidates,
        max_context_tokens=max_budget,
        top_n=5,
        score_threshold=0.0,  # Accept all candidates to test budget constraint
    )

    print(f"  Max Context Tokens: {max_budget}")
    print(f"  Chunks Admitted: {len(bundle.reranked_chunks)} (Expected: 2)")
    print(f"  Total Tokens Used: {bundle.total_tokens_used} (Expected: 400)")
    print(f"  Tokens Remaining: {bundle.tokens_remaining} (Expected: 50)")

    assert len(bundle.reranked_chunks) == 2, f"Expected 2 chunks, got {len(bundle.reranked_chunks)}"
    assert bundle.total_tokens_used == 400, f"Expected 400 tokens, got {bundle.total_tokens_used}"
    assert bundle.tokens_remaining == 50, f"Expected 50 tokens remaining, got {bundle.tokens_remaining}"
    assert bundle.total_tokens_used <= max_budget, "Budget ceiling breached!"
    print("  -> PASSED.")


def test_4_zero_latency_token_accounting():
    print("\n[TEST 4] Testing Zero-Latency Token Accounting from Metadata...")
    query = "Transformer model"
    cand = _create_mock_candidate("c_meta", "doc_test", "Some text snippet", token_count=314)

    bundle = rerank_and_assemble(query=query, candidates=[cand], score_threshold=0.0)
    assert len(bundle.reranked_chunks) == 1
    admitted = bundle.reranked_chunks[0]

    assert admitted.token_count == 314, f"Expected exact token_count 314 from metadata, got {admitted.token_count}"
    assert bundle.total_tokens_used == 314, f"Expected total tokens 314, got {bundle.total_tokens_used}"
    print(f"  Directly extracted metadata token_count: {admitted.token_count} (0 tokenizer overhead).")
    print("  -> PASSED.")


def test_5_structured_markdown_context_formatting():
    print("\n[TEST 5] Testing Structured Citation Markdown Formatting...")
    query = "Transformer encoder structure"
    cand = _create_mock_candidate(
        chunk_id="chunk_007",
        doc_id="attention_is_all_you_need",
        text="The encoder is composed of a stack of N = 6 identical layers.",
        page=3,
        section="Encoder and Decoder Stacks",
        token_count=25,
    )

    bundle = rerank_and_assemble(query=query, candidates=[cand], score_threshold=0.0)
    ctx = bundle.assembled_context

    expected_anchor = "[SOURCE: attention_is_all_you_need | PAGE: 3 | SECTION: Encoder and Decoder Stacks]"
    print(f"  Formatted Context Block:\n{ctx}")

    assert expected_anchor in ctx, f"Missing expected citation anchor '{expected_anchor}'"
    assert "The encoder is composed of a stack of N = 6 identical layers." in ctx
    assert "--------------------------------------------------" in ctx
    print("  -> PASSED.")


def test_6_end_to_end_pipeline():
    print("\n[TEST 6] Testing End-to-End Pipeline (Phase 7 -> Phase 8 -> Phase 9)...")
    p7_opt = _load_module_from_path("p7_opt", phase7_dir / "optimizer.py")
    p8_ret = _load_module_from_path("p8_ret", phase8_dir / "retriever.py")

    user_query = "What is the training hardware used in attention_is_all_you_need on page 6?"
    
    # 1. Phase 7: Query Understanding & Optimization
    bundle_p7 = p7_opt.optimize_query(user_query=user_query, tenant_id="nepal_ai_corp")
    print(f"  Phase 7 Rewritten: '{bundle_p7.rewritten_query}'")
    print(f"  Phase 7 Filters: {bundle_p7.metadata_filters}")

    # 2. Phase 8: Hybrid Retrieval (Dense + BM25 + RRF)
    candidates_p8 = p8_ret.retrieve(query_bundle=bundle_p7, top_k=10, rrf_k=60)
    print(f"  Phase 8 Candidates Retrieved: {len(candidates_p8)}")
    assert len(candidates_p8) > 0, "Phase 8 returned 0 candidates"

    # 3. Phase 9: Cross-Encoder Reranking & Context Assembly
    bundle_p9 = rerank_and_assemble(
        query=bundle_p7.rewritten_query,
        candidates=candidates_p8,
        max_context_tokens=1500,
        top_n=3,
        score_threshold=0.10,
    )

    print(f"  Phase 9 Admitted Chunks: {len(bundle_p9.reranked_chunks)}")
    print(f"  Phase 9 Tokens Used: {bundle_p9.total_tokens_used}")
    print(f"  Phase 9 Has Sufficient Context: {bundle_p9.has_sufficient_context}")
    print(f"  Phase 9 Execution Latency: {bundle_p9.rerank_latency_ms:.2f}ms")

    assert bundle_p9.has_sufficient_context is True
    assert len(bundle_p9.reranked_chunks) > 0
    assert bundle_p9.total_tokens_used <= 1500
    print("  -> PASSED (3-Phase Online Pipeline seamlessly integrated).")


def test_7_latency_sla():
    print("\n[TEST 7] Testing Cross-Encoder Reranker Latency SLA (< 80ms on CPU)...")
    query = "Multi-head attention mechanism and scaled dot-product attention"
    
    # Generate 15 candidate passages
    candidates = [
        _create_mock_candidate(f"chunk_{i}", "doc1", f"Passage {i} discussing attention mechanism and neural network layers.", token_count=30)
        for i in range(15)
    ]

    # Warm-up run
    rerank_and_assemble(query=query, candidates=candidates[:2])

    # Benchmark 3 runs
    latencies = []
    for _ in range(3):
        t0 = time.perf_counter()
        bundle = rerank_and_assemble(query=query, candidates=candidates, top_n=5)
        lat = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat)

    avg_lat = sum(latencies) / len(latencies)
    min_lat = min(latencies)
    print(f"  Latencies across 3 runs: {[round(l, 2) for l in latencies]} ms")
    print(f"  Average Execution Latency: {avg_lat:.2f}ms (Min: {min_lat:.2f}ms)")

    assert avg_lat < 80.0, f"Average latency {avg_lat:.2f}ms exceeded 80ms SLA!"
    print(f"  -> PASSED (Executed in {avg_lat:.2f}ms < 80ms SLA ceiling).")


def run_all_tests():
    print("=" * 75)
    print("STARTING ONLINE PHASE 3 (RERANKING & CONTEXT ASSEMBLY) VERIFICATION")
    print("=" * 75)

    tests = [
        ("Test 1: Cross-Encoder Scoring Accuracy", test_1_cross_encoder_scoring),
        ("Test 2: Confidence Cutoff (Anti-Hallucination)", test_2_confidence_cutoff_anti_hallucination),
        ("Test 3: Strict Token Budget Enforcement", test_3_strict_token_budget_packing),
        ("Test 4: Zero-Latency Token Accounting", test_4_zero_latency_token_accounting),
        ("Test 5: Structured Citation Markdown Formatting", test_5_structured_markdown_context_formatting),
        ("Test 6: End-to-End Online Pipeline (P7 -> P8 -> P9)", test_6_end_to_end_pipeline),
        ("Test 7: Latency Benchmark (< 80ms SLA)", test_7_latency_sla),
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
