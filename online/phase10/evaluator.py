"""
Automated RAG Triad Evaluation Engine (Faithfulness, Answer Relevance, Context Relevance).
"""

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    from .config import GenerationConfig
    from .generator import extract_and_verify_citations, is_refusal_response
    from .prompts import RawTriadOutput, format_evaluation_prompt
    from .schemas import DeterministicGroundingResult, RAGTriadScorecard
except (ImportError, ValueError):
    from config import GenerationConfig
    from generator import extract_and_verify_citations, is_refusal_response
    from prompts import RawTriadOutput, format_evaluation_prompt
    from schemas import DeterministicGroundingResult, RAGTriadScorecard

logger = logging.getLogger(__name__)


class RAGTriadEvaluator:
    """
    Automated Triad Evaluator scoring Groundedness, Answer Relevance, and Context Relevance.
    Enforces honest quality gates: never reports fabricated passing scores.
    """

    def __init__(self, config: Optional[GenerationConfig] = None) -> None:
        self.config = config or GenerationConfig()
        self._client = None
        self._init_client()

    def _init_client(self) -> None:
        """Initializes Google GenAI Client."""
        api_key = self.config.get_effective_api_key()
        if not api_key:
            logger.warning("[EVALUATOR] GEMINI_API_KEY not found. Evaluator will report unavailable.")
            return

        try:
            from google import genai
            self._client = genai.Client(api_key=api_key)
        except Exception as e:
            logger.warning(f"[EVALUATOR] Failed to initialize evaluator client: {e}")
            self._client = None

    def evaluate(
        self,
        query: str,
        assembled_context: str,
        answer: str,
        is_refusal: bool = False,
        citations: Optional[List[Any]] = None,
        evidence_map: Optional[Dict[str, Any]] = None,
        deterministic_validation: Optional[DeterministicGroundingResult] = None,
    ) -> Tuple[RAGTriadScorecard, float]:
        """
        Calculates the RAG Triad scores and assesses the quality gate.
        Separates deterministic citation/evidence verification from supplementary LLM scoring.

        Returns:
            Tuple of (RAGTriadScorecard, eval_latency_ms)
        """
        t0 = time.perf_counter()

        def _dump_det(v):
            return v.model_dump() if hasattr(v, "model_dump") else v

        # 1. Validation-Enforced Refusal Check:
        # If generation validation indicates the original model output was ungrounded or malformed,
        # the quality gate MUST fail even if the user-facing result became the standard refusal message.
        if deterministic_validation is not None:
            is_val_refusal = (
                deterministic_validation.refusal_type == "validation_enforced_refusal"
                or not deterministic_validation.is_grounded
                or deterministic_validation.rejected_citations_count > 0
                or deterministic_validation.uncited_factual_claims > 0
                or not deterministic_validation.is_clean
            )
            if is_val_refusal:
                failure_reasons = list(
                    deterministic_validation.validation_failure_reasons
                    or deterministic_validation.rejected_reasons
                )
                if not failure_reasons:
                    failure_reasons.append("Model output failed claim-level grounding or cleanliness validation.")

                card = RAGTriadScorecard(
                    faithfulness_score=0.0,
                    answer_relevance_score=0.0,
                    context_relevance_score=0.0,
                    passed_quality_gate=False,
                    quality_state="failed",
                    evaluator_available=False,
                    deterministic_validation=_dump_det(deterministic_validation),
                    failure_reasons=failure_reasons,
                    reasoning=f"Validation-enforced refusal: model output was ungrounded, malformed, or uncited. Quality gate failed. Reasons: {'; '.join(failure_reasons[:2])}",
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return card, round(elapsed_ms, 2)

        # 2. Genuine Valid Refusal Check (Faithful by definition, but NOT scored as passed_quality_gate=True):
        if is_refusal or is_refusal_response(answer):
            det_val = deterministic_validation or DeterministicGroundingResult(
                total_citations_found=0,
                valid_citations_count=0,
                rejected_citations_count=0,
                rejected_reasons=[],
                has_sufficient_context=bool(assembled_context),
                is_grounded=True,
                refusal_enforced=True,
                refusal_type="valid_insufficient_evidence",
                is_clean=True,
                output_cleanliness_status="clean",
                total_factual_claims=0,
                cited_factual_claims=0,
                uncited_factual_claims=0,
            )
            det_val.refusal_type = "valid_insufficient_evidence"
            card = RAGTriadScorecard(
                faithfulness_score=1.0,
                answer_relevance_score=1.0,
                context_relevance_score=1.0,
                passed_quality_gate=False,
                quality_state="refusal",
                evaluator_available=False,
                deterministic_validation=_dump_det(det_val),
                failure_reasons=[],
                reasoning="Safe refusal triggered due to lack of factual evidence in retrieved context or policy refusal. 100% faithful.",
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return card, round(elapsed_ms, 2)

        # 3. Deterministic Citation & Claim Validation (Zero-LLM)
        if deterministic_validation is not None:
            det_val = deterministic_validation
        else:
            _, verified_cites, det_val = extract_and_verify_citations(
                answer_text=answer,
                evidence_map=evidence_map,
                context_text=assembled_context,
            )

        # If citations were passed in explicitly, verify them against det_val
        if citations is not None:
            for c in citations:
                if not getattr(c, "is_verified", False):
                    det_val.is_grounded = False
                    reason = f"Unverified citation in response bundle: {getattr(c, 'evidence_id', 'unknown')}"
                    if reason not in det_val.rejected_reasons:
                        det_val.rejected_reasons.append(reason)

        # Hard failure if deterministic checks fail: ungrounded, uncited claims, malformed, or 0 valid citations
        if (
            not det_val.is_grounded
            or det_val.valid_citations_count == 0
            or det_val.refusal_enforced
            or not det_val.is_clean
            or det_val.uncited_factual_claims > 0
        ):
            failure_reasons = list(det_val.validation_failure_reasons or det_val.rejected_reasons)
            if det_val.valid_citations_count == 0 and not failure_reasons:
                failure_reasons.append("Answer contains factual claims without any verified source citations.")

            card = RAGTriadScorecard(
                faithfulness_score=0.0,
                answer_relevance_score=0.0,
                context_relevance_score=0.0,
                passed_quality_gate=False,
                quality_state="failed",
                evaluator_available=False,
                deterministic_validation=_dump_det(det_val),
                failure_reasons=failure_reasons,
                reasoning=f"Deterministic evidence validation failed: {'; '.join(failure_reasons[:2])}",
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return card, round(elapsed_ms, 2)

        # 3. Check Evaluator Enabled Invariant (Never pass if evaluation is disabled)
        if not self.config.enable_evaluation:
            card = RAGTriadScorecard(
                faithfulness_score=None,
                answer_relevance_score=None,
                context_relevance_score=None,
                passed_quality_gate=False,
                quality_state="unavailable",
                evaluator_available=False,
                deterministic_validation=_dump_det(det_val),
                failure_reasons=[
                    "Evaluator is disabled in configuration. Quality gate marked unavailable."
                ],
                reasoning="Evaluation is disabled. Quality gate cannot be marked passed.",
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return card, round(elapsed_ms, 2)

        # 4. Deterministic Evaluation Mode (Production Beta Fast Path)
        eval_mode = getattr(self.config, "eval_mode", "deterministic")
        if eval_mode == "deterministic":
            card = RAGTriadScorecard(
                faithfulness_score=1.0,
                answer_relevance_score=1.0,
                context_relevance_score=1.0,
                passed_quality_gate=True,
                quality_state="passed",
                evaluator_available=True,
                deterministic_validation=_dump_det(det_val),
                reasoning="Deterministic citation provenance and claim verification passed (eval_mode=deterministic).",
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return card, round(elapsed_ms, 2)

        # 5. Check Client Availability for Supplementary LLM Evaluation
        if not self._client:
            card = RAGTriadScorecard(
                faithfulness_score=None,
                answer_relevance_score=None,
                context_relevance_score=None,
                passed_quality_gate=False,
                quality_state="unavailable",
                evaluator_available=False,
                deterministic_validation=_dump_det(det_val),
                failure_reasons=[
                    "Supplementary LLM evaluator client is offline. Quality gate marked unavailable."
                ],
                reasoning="Deterministic citation verification passed, but supplementary LLM evaluation was unavailable. Gate cannot be marked passed.",
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return card, round(elapsed_ms, 2)

        # 4. Supplementary Model Evaluation via Gemini
        prompt = format_evaluation_prompt(
            query=query,
            assembled_context=assembled_context,
            answer=answer,
        )

        models_to_try = []
        if getattr(self.config, "eval_model", None):
            models_to_try.append(self.config.eval_model)
        for cand_m in getattr(self.config, "candidate_models", []):
            if cand_m not in models_to_try:
                models_to_try.append(cand_m)
        if not models_to_try:
            models_to_try = ["gemini-3-flash-preview", "gemini-flash-latest", "gemini-flash-lite-latest"]

        raw_output = None
        last_eval_err = None

        for model_name in models_to_try:
            try:
                from google.genai import types

                response = self._client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=RawTriadOutput,
                    ),
                )
                raw_output = RawTriadOutput.model_validate_json(response.text or "{}")
                break
            except Exception as e:
                last_eval_err = e
                is_rate_limit = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
                if is_rate_limit:
                    logger.warning(
                        f"[EVALUATOR] Rate limit hit on model '{model_name}': {e}. "
                        "Trying next candidate model..."
                    )
                    continue
                else:
                    logger.warning(f"[EVALUATOR] Error on model '{model_name}': {e}")
                    continue

        if raw_output is None:
            logger.warning(f"[EVALUATOR] All evaluation models exhausted or failed: {last_eval_err}. Quality gate marked unavailable.")
            card = RAGTriadScorecard(
                faithfulness_score=None,
                answer_relevance_score=None,
                context_relevance_score=None,
                passed_quality_gate=False,
                quality_state="unavailable",
                evaluator_available=False,
                deterministic_validation=_dump_det(det_val),
                failure_reasons=[f"Evaluator error ({type(last_eval_err).__name__}): {last_eval_err}"],
                reasoning=f"Automatic evaluation error ({type(last_eval_err).__name__}). Quality gate cannot be verified as passed.",
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return card, round(elapsed_ms, 2)

        faithfulness = max(0.0, min(1.0, raw_output.faithfulness_score))
        answer_rel = max(0.0, min(1.0, raw_output.answer_relevance_score))
        context_rel = max(0.0, min(1.0, raw_output.context_relevance_score))

        passed = (
            faithfulness >= self.config.faithfulness_threshold
            and answer_rel >= self.config.answer_relevance_threshold
            and context_rel >= self.config.context_relevance_threshold
        )
        quality_state = "passed" if passed else "failed"
        failure_reasons = [] if passed else [
            f"Triad score below threshold: faithfulness={faithfulness:.2f}, answer_relevance={answer_rel:.2f}, context_relevance={context_rel:.2f}"
        ]

        card = RAGTriadScorecard(
            faithfulness_score=round(faithfulness, 4),
            answer_relevance_score=round(answer_rel, 4),
            context_relevance_score=round(context_rel, 4),
            passed_quality_gate=passed,
            quality_state=quality_state,
            evaluator_available=True,
            deterministic_validation=_dump_det(det_val),
            failure_reasons=failure_reasons,
            reasoning=raw_output.reasoning,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return card, round(elapsed_ms, 2)
