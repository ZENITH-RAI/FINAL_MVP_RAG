"""
Comprehensive Acceptance Verification Suite for Online Phase 4 (Phase 10):
Grounded Generation & RAG Triad Evaluation.

Tests:
1. Grounded Generation with Deterministic Inline Citations
2. Structured Citation Extraction & Verification
3. Anti-Hallucination Refusal Gate
4. Automated RAG Triad Evaluation Engine (Faithfulness, Answer Relevance, Context Relevance)
5. Streaming Response Verification
6. End-to-End Master Pipeline (RAGSession multi-turn chat across Phases 7-10)
7. Pipeline Telemetry & Granular Latency Accounting
"""

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add current phase10 directory to top of sys.path
curr_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(curr_dir))

from config import GenerationConfig
from evaluator import RAGTriadEvaluator
from generator import GroundedGenerator
from pipeline import RAGPipeline, RAGSession
from schemas import (
    CitationItem,
    PipelineTelemetry,
    RAGResponseBundle,
    RAGTriadScorecard,
)

# Dynamically import Phase 9 schemas
phase9_dir = curr_dir.parent / "phase9(crossencoderre-contextbudg)"
import importlib.util
def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

p9_schemas = _load_module("p9_schemas", phase9_dir / "schemas.py")
ContextAssemblyBundle = p9_schemas.ContextAssemblyBundle
RerankedChunk = p9_schemas.RerankedChunk

TENANT_ID = "nepal_ai_corp"


def _create_sample_context_bundle() -> Any:
    chunk1 = RerankedChunk(
        chunk_id="chunk_000010",
        doc_id="attention_is_all_you_need",
        page=3,
        section="Model Architecture",
        text="The Transformer follows this overall architecture using stacked self-attention and point-wise, fully connected layers for both the encoder and decoder.",
        rerank_score=0.95,
        original_rrf_rank=1,
        token_count=35,
    )
    chunk2 = RerankedChunk(
        chunk_id="chunk_000017",
        doc_id="attention_is_all_you_need",
        page=4,
        section="Multi-Head Attention",
        text="Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions.",
        rerank_score=0.92,
        original_rrf_rank=2,
        token_count=30,
    )

    assembled = (
        "[SOURCE: attention_is_all_you_need | PAGE: 3 | SECTION: Model Architecture]\n"
        f"{chunk1.text}\n"
        "--------------------------------------------------\n\n"
        "[SOURCE: attention_is_all_you_need | PAGE: 4 | SECTION: Multi-Head Attention]\n"
        f"{chunk2.text}\n"
        "--------------------------------------------------"
    )

    return ContextAssemblyBundle(
        reranked_chunks=[chunk1, chunk2],
        assembled_context=assembled,
        total_tokens_used=65,
        tokens_remaining=2435,
        has_sufficient_context=True,
        rerank_latency_ms=45.0,
    )


def test_1_grounded_generation_with_citations():
    print("\n[TEST 1] Testing Grounded Generation with Deterministic Inline Citations...")
    generator = GroundedGenerator()
    query = "What is the function of multi-head attention in the Transformer?"
    bundle = _create_sample_context_bundle()

    answer, citations, is_refusal, latency = generator.generate(query=query, context_bundle=bundle)
    
    print(f"  Generated Answer:\n{answer}")
    print(f"  Is Refusal: {is_refusal}")
    print(f"  Generation Latency: {latency:.2f}ms")

    assert is_refusal is False, "Model unexpectedly refused a supported query"
    assert "[Doc:" in answer and "Page:" in answer and "Section:" in answer, (
        f"Answer missing inline citation tags: {answer}"
    )
    print("  -> PASSED.")


def test_2_structured_citation_extraction():
    print("\n[TEST 2] Testing Structured Citation Extraction & Verification...")
    generator = GroundedGenerator()
    query = "Describe the Transformer architecture and multi-head attention."
    bundle = _create_sample_context_bundle()

    answer, citations, is_refusal, latency = generator.generate(query=query, context_bundle=bundle)
    
    print(f"  Extracted Citations Count: {len(citations)}")
    for c in citations:
        print(f"    - Doc: {c.doc_id}, Page: {c.page}, Section: {c.section}")

    assert len(citations) > 0, "No structured citations were parsed"
    assert any(c.doc_id == "attention_is_all_you_need" for c in citations)
    assert any(c.page in (3, 4) for c in citations)
    print("  -> PASSED.")


def test_3_anti_hallucination_refusal_gate():
    print("\n[TEST 3] Testing Anti-Hallucination Refusal Gate...")
    generator = GroundedGenerator()
    
    # Bundle where has_sufficient_context is False
    insufficient_bundle = ContextAssemblyBundle(
        reranked_chunks=[],
        assembled_context="",
        total_tokens_used=0,
        tokens_remaining=2500,
        has_sufficient_context=False,
        rerank_latency_ms=20.0,
    )

    query = "What was Napoleon's favorite strategy at Waterloo?"
    answer, citations, is_refusal, latency = generator.generate(query=query, context_bundle=insufficient_bundle)

    print(f"  Refusal Output: {answer}")
    print(f"  Is Refusal: {is_refusal}")
    print(f"  Citations Count: {len(citations)}")

    assert is_refusal is True, "Refusal gate failed to trigger"
    assert "cannot find sufficient factual information" in answer.lower()
    assert len(citations) == 0
    print("  -> PASSED (Zero-hallucination policy enforced).")


def test_4_automated_rag_triad_evaluation():
    print("\n[TEST 4] Testing Automated RAG Triad Evaluation Engine...")
    evaluator = RAGTriadEvaluator()
    bundle = _create_sample_context_bundle()
    query = "What is the function of multi-head attention?"
    answer = (
        "Multi-head attention allows the model to jointly attend to information from different "
        "representation subspaces at different positions [Doc: attention_is_all_you_need | Page: 4 | Section: Multi-Head Attention]."
    )

    scorecard, eval_lat = evaluator.evaluate(
        query=query,
        assembled_context=bundle.assembled_context,
        answer=answer,
        is_refusal=False,
    )

    print(f"  Faithfulness:      {scorecard.faithfulness_score:.4f} (Threshold: >= 0.90)")
    print(f"  Answer Relevance:  {scorecard.answer_relevance_score:.4f} (Threshold: >= 0.85)")
    print(f"  Context Relevance: {scorecard.context_relevance_score:.4f} (Threshold: >= 0.70)")
    print(f"  Passed Gate:       {scorecard.passed_quality_gate}")
    print(f"  Reasoning:         {scorecard.reasoning}")
    print(f"  Eval Latency:      {eval_lat:.2f}ms")

    assert scorecard.faithfulness_score >= 0.90, f"Faithfulness below threshold: {scorecard.faithfulness_score}"
    assert scorecard.answer_relevance_score >= 0.85, f"Answer relevance below threshold: {scorecard.answer_relevance_score}"
    assert scorecard.context_relevance_score >= 0.70, f"Context relevance below threshold: {scorecard.context_relevance_score}"
    assert scorecard.passed_quality_gate is True, "Quality gate unexpectedly failed"
    print("  -> PASSED.")


def test_5_streaming_response():
    print("\n[TEST 5] Testing Streaming Token Generation...")
    generator = GroundedGenerator()
    query = "Briefly summarize the Transformer architecture."
    bundle = _create_sample_context_bundle()

    chunks_received = []
    for token in generator.generate_stream(query=query, context_bundle=bundle):
        chunks_received.append(token)

    full_stream_text = "".join(chunks_received)
    print(f"  Streamed Tokens Yield Count: {len(chunks_received)}")
    print(f"  Full Streamed Text: {full_stream_text[:120]}...")

    assert len(chunks_received) > 0, "Streaming yielded zero chunks"
    assert len(full_stream_text.strip()) > 0
    print("  -> PASSED.")


def test_6_end_to_end_master_pipeline():
    print("\n[TEST 6] Testing Master End-to-End Pipeline (RAGSession across Phases 7-10)...")
    session = RAGSession(tenant_id=TENANT_ID)

    # Turn 1: Conversational Chitchat (Should trigger short-circuit bypass)
    print("  --- Turn 1: Chitchat Short-Circuit ---")
    resp1 = session.chat("Hello there, how are you?")
    print(f"    Answer: {resp1.answer}")
    print(f"    Total Latency: {resp1.telemetry.total_latency_ms:.2f}ms")
    assert resp1.telemetry.retrieval_latency_ms == 0.0, "Short-circuit failed to bypass retrieval"
    assert resp1.is_refusal is False
    assert resp1.evaluation.passed_quality_gate is True

    # Turn 2: Factual Domain Query (Full Pipeline)
    print("  --- Turn 2: Domain Factual Query ---")
    resp2 = session.chat("What is the attention mechanism in attention_is_all_you_need on page 3?")
    print(f"    Answer:\n{resp2.answer}")
    print(f"    Citations Count: {len(resp2.citations)}")
    print(f"    Faithfulness: {resp2.evaluation.faithfulness_score:.2f}")
    print(f"    Total Latency: {resp2.telemetry.total_latency_ms:.2f}ms")
    assert len(resp2.citations) > 0, "No citations generated for domain query"
    assert resp2.evaluation.passed_quality_gate is True

    # Turn 3: Follow-Up Query with Coreference Resolution
    print("  --- Turn 3: Contextual Follow-Up with Pronoun Resolution ---")
    resp3 = session.chat("On page 6, what training hardware was used for it?")
    print(f"    Answer:\n{resp3.answer}")
    print(f"    Citations Count: {len(resp3.citations)}")
    print(f"    Faithfulness: {resp3.evaluation.faithfulness_score:.2f}")
    print(f"    Answer Relevance: {resp3.evaluation.answer_relevance_score:.2f}")
    print(f"    Context Relevance: {resp3.evaluation.context_relevance_score:.2f}")
    print(f"    Passed Quality Gate: {resp3.evaluation.passed_quality_gate}")
    print(f"    Total Latency: {resp3.telemetry.total_latency_ms:.2f}ms")
    assert resp3.evaluation.faithfulness_score >= 0.90, "Faithfulness below 0.90"
    assert resp3.evaluation.answer_relevance_score >= 0.85, "Answer relevance below 0.85"
    assert resp3.evaluation.passed_quality_gate is True, f"Quality gate failed: {resp3.evaluation.reasoning}"

    print("  -> PASSED (Multi-turn RAGSession successfully validated).")


def test_7_telemetry_accounting():
    print("\n[TEST 7] Testing Pipeline Telemetry & Granular Latency Breakdown...")
    session = RAGSession(tenant_id=TENANT_ID)
    resp = session.chat("Explain multi-head attention.")
    
    t = resp.telemetry
    print(f"  Optimizer Latency:   {t.optimizer_latency_ms:.2f}ms")
    print(f"  Retrieval Latency:   {t.retrieval_latency_ms:.2f}ms")
    print(f"  Rerank Latency:      {t.rerank_latency_ms:.2f}ms")
    print(f"  Generation Latency:  {t.generation_latency_ms:.2f}ms")
    print(f"  Evaluation Latency:  {t.eval_latency_ms:.2f}ms")
    print(f"  Total Pipeline Time: {t.total_latency_ms:.2f}ms")

    assert t.optimizer_latency_ms > 0
    assert t.retrieval_latency_ms > 0
    assert t.rerank_latency_ms > 0
    assert t.generation_latency_ms > 0
    assert t.total_latency_ms > 0
    print("  -> PASSED.")


def run_all_tests():
    print("=" * 75)
    print("STARTING ONLINE PHASE 4 (PHASE 10) ACCEPTANCE VERIFICATION RUNNER")
    print("=" * 75)

    tests = [
        ("Test 1: Grounded Generation with Citations", test_1_grounded_generation_with_citations),
        ("Test 2: Structured Citation Extraction", test_2_structured_citation_extraction),
        ("Test 3: Anti-Hallucination Refusal Gate", test_3_anti_hallucination_refusal_gate),
        ("Test 4: Automated RAG Triad Evaluation", test_4_automated_rag_triad_evaluation),
        ("Test 5: Streaming Token Generation", test_5_streaming_response),
        ("Test 6: End-to-End Master Pipeline (RAGSession)", test_6_end_to_end_master_pipeline),
        ("Test 7: Pipeline Telemetry & Latency Accounting", test_7_telemetry_accounting),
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
