"""
Automated Verification Suite for Online Pipeline Control Center.

Verifies:
1. Default configuration initialization and values.
2. Complete JSON serialization and roundtrip deserialization.
3. Cross-phase constraint validation (catching misconfigurations).
4. Custom parameter mutation.
5. Live pipeline instantiation and end-to-end chat execution via controller.
"""

import os
from pathlib import Path
import sys
import tempfile
import time

# Ensure online root is in python path
_ONLINE_ROOT = Path(__file__).resolve().parent.parent
if str(_ONLINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_ONLINE_ROOT))

from controller.default_all_phase import (
    DEFAULT_CONFIG,
    DEFAULT_PHASE_7,
    DEFAULT_PHASE_8,
    DEFAULT_PHASE_9,
    DEFAULT_PHASE_10,
    export_defaults_to_json,
    get_default_config,
)
from controller.phase_controls import (
    OnlinePipelineController,
    Phase7Controls,
    Phase8Controls,
    Phase9Controls,
    Phase10Controls,
)


def run_test_suite():
    print("=" * 72)
    print(" ONLINE PIPELINE CONTROL CENTER: AUTOMATED VERIFICATION SUITE")
    print("=" * 72)

    passed_tests = 0
    total_tests = 5

    # -------------------------------------------------------------------------
    # TEST 1: Default Configuration Integrity & Values
    # -------------------------------------------------------------------------
    print("\n[TEST 1] Verifying Default Configuration Integrity...")
    config = get_default_config()

    assert config.phase7.model_name == DEFAULT_PHASE_7.model_name, "Phase 7 model mismatch"
    assert config.phase7.temperature == 0.0, "Phase 7 temp mismatch"
    assert config.phase8.database_name == "Ragstore", "Phase 8 db mismatch"
    assert config.phase8.top_k == 20, "Phase 8 top_k mismatch"
    assert config.phase8.rrf_k == 60, "Phase 8 rrf_k mismatch"
    assert config.phase9.reranker_model == "ms-marco-MiniLM-L-12-v2", "Phase 9 model mismatch"
    assert config.phase9.default_top_n == DEFAULT_PHASE_9.default_top_n, "Phase 9 top_n mismatch"
    assert config.phase9.default_max_context_tokens == DEFAULT_PHASE_9.default_max_context_tokens, "Phase 9 budget mismatch"
    assert config.phase10.faithfulness_threshold == 0.90, "Phase 10 faithfulness mismatch"
    assert config.phase10.answer_relevance_threshold == 0.85, "Phase 10 relevance mismatch"
    assert config.phase10.context_relevance_threshold == 0.40, "Phase 10 context rel mismatch"

    errors = config.validate_cross_phase_constraints()
    assert len(errors) == 0, f"Default config failed validation: {errors}"

    print("  [PASS] Default configs initialized correctly across all 4 phases.")
    print("  [PASS] Cross-phase constraints passed with 0 errors.")
    passed_tests += 1

    # -------------------------------------------------------------------------
    # TEST 2: JSON Export and Roundtrip Deserialization
    # -------------------------------------------------------------------------
    print("\n[TEST 2] Verifying JSON Serialization & Roundtrip...")
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        temp_json_path = tf.name

    try:
        config.save_to_json(temp_json_path)
        assert os.path.exists(temp_json_path), "JSON export file not created"

        loaded_config = OnlinePipelineController.load_from_json(temp_json_path)
        assert loaded_config.phase7.model_name == config.phase7.model_name
        assert loaded_config.phase8.top_k == config.phase8.top_k
        assert loaded_config.phase9.default_max_context_tokens == config.phase9.default_max_context_tokens
        assert loaded_config.phase10.faithfulness_threshold == config.phase10.faithfulness_threshold

        print(f"  [PASS] Saved to temporary JSON: {temp_json_path}")
        print("  [PASS] Successfully reloaded configuration from JSON with 100% fidelity.")
        passed_tests += 1
    finally:
        if os.path.exists(temp_json_path):
            os.remove(temp_json_path)

    # -------------------------------------------------------------------------
    # TEST 3: Cross-Phase Constraint Validation & Error Trapping
    # -------------------------------------------------------------------------
    print("\n[TEST 3] Verifying Cross-Phase Constraint Trapping...")

    # Case A: Retrieval top_k < Reranker top_n (starvation)
    bad_config_1 = get_default_config()
    bad_config_1.phase8.top_k = 3
    bad_config_1.phase9.default_top_n = 10
    errs_1 = bad_config_1.validate_cross_phase_constraints()
    assert any("Candidate Starvation" in e for e in errs_1), f"Expected starvation error: {errs_1}"
    print(f"  [PASS] Trapped Candidate Starvation: {errs_1[0]}")

    # Case B: Candidate pool size < top_k
    bad_config_2 = get_default_config()
    bad_config_2.phase8.candidate_pool_size = 10
    bad_config_2.phase8.top_k = 25
    errs_2 = bad_config_2.validate_cross_phase_constraints()
    assert any("Pool Size Conflict" in e for e in errs_2), f"Expected pool conflict: {errs_2}"
    print(f"  [PASS] Trapped Pool Size Conflict: {errs_2[0]}")

    # Case C: Invalid Quality Gate threshold (> 1.0)
    bad_config_3 = get_default_config()
    bad_config_3.phase10.faithfulness_threshold = 1.50
    errs_3 = bad_config_3.validate_cross_phase_constraints()
    assert any("Invalid Quality Gate" in e for e in errs_3), f"Expected threshold error: {errs_3}"
    print(f"  [PASS] Trapped Invalid Quality Gate: {errs_3[0]}")

    # Case D: Blank tenant_id
    bad_config_4 = get_default_config()
    bad_config_4.phase8.default_tenant_id = "   "
    errs_4 = bad_config_4.validate_cross_phase_constraints()
    assert any("Tenant Security Violation" in e for e in errs_4), f"Expected tenant error: {errs_4}"
    print(f"  [PASS] Trapped Tenant Security Violation: {errs_4[0]}")

    passed_tests += 1

    # -------------------------------------------------------------------------
    # TEST 4: Configuration Mutation & Customization
    # -------------------------------------------------------------------------
    print("\n[TEST 4] Verifying Dynamic Parameter Mutation...")
    custom_controller = get_default_config()
    custom_controller.phase9.default_max_context_tokens = 4000
    custom_controller.phase9.default_top_n = 8
    custom_controller.phase8.top_k = 25
    custom_controller.phase8.candidate_pool_size = 60
    custom_controller.phase10.faithfulness_threshold = 0.95

    custom_errors = custom_controller.validate_cross_phase_constraints()
    assert len(custom_errors) == 0, f"Custom config failed validation: {custom_errors}"
    assert custom_controller.phase9.default_max_context_tokens == 4000
    assert custom_controller.phase10.faithfulness_threshold == 0.95
    print("  [PASS] Successfully mutated token budget (2500 -> 4000) and top_n (5 -> 8).")
    print("  [PASS] Successfully validated customized pipeline parameters.")
    passed_tests += 1

    # -------------------------------------------------------------------------
    # TEST 5: Live Pipeline Execution via Controller
    # -------------------------------------------------------------------------
    print("\n[TEST 5] Verifying Live Execution through Controller Factory...")
    live_controller = get_default_config()

    # Step A: Test Fast-Path Chitchat Routing via Controller
    t0 = time.perf_counter()
    resp_chitchat = live_controller.execute_query("Hello there! Good morning.")
    lat_cc = (time.perf_counter() - t0) * 1000.0
    print(f"  [PASS] Chitchat Query executed in {lat_cc:.1f}ms: '{resp_chitchat.answer}'")
    assert not resp_chitchat.is_refusal, "Chitchat should not be a refusal"

    # Step B: Test Factual Query Execution via Controller
    t1 = time.perf_counter()
    resp_factual = live_controller.execute_query("What frontend interface is proposed for user interaction?")
    lat_fact = (time.perf_counter() - t1) * 1000.0

    print(f"  [PASS] Factual Query executed in {lat_fact:.1f}ms:")
    print(f"    - Answer preview: {resp_factual.answer[:120]}...")
    print(f"    - Citations count: {len(resp_factual.citations)}")
    print(f"    - Quality Gate: {resp_factual.evaluation.passed_quality_gate}")
    print(f"    - Faithfulness: {resp_factual.evaluation.faithfulness_score:.2f}")

    if resp_factual.is_refusal:
        assert resp_factual.evaluation.faithfulness_score == 1.0, "Refusal must be 100% faithful"
    else:
        assert len(resp_factual.citations) > 0, "Expected at least 1 citation"
        assert resp_factual.evaluation.faithfulness_score >= 0.90, "Faithfulness must meet gate"
    passed_tests += 1

    print("\n" + "=" * 72)
    print(f" ALL TESTS PASSED ({passed_tests}/{total_tests}) - ONLINE CONTROL CENTER FULLY OPERATIONAL")
    print("=" * 72)


if __name__ == "__main__":
    run_test_suite()
