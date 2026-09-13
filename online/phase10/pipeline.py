"""
Master End-to-End Online RAG Pipeline and Interactive Session Orchestrator.

Seamlessly ties all 4 online phases:
Phase 7 (Query Optimizer) -> Phase 8 (Hybrid Retrieval) ->
Phase 9 (Cross-Encoder & Budget) -> Phase 10 (Grounded Generation & Triad Evaluation)
"""

import logging
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

try:
    from .config import GenerationConfig
    from .evaluator import RAGTriadEvaluator
    from .generator import GroundedGenerator
    from .schemas import PipelineTelemetry, RAGResponseBundle, RAGTriadScorecard
except (ImportError, ValueError):
    try:
        from config import GenerationConfig
        from evaluator import RAGTriadEvaluator
        from generator import GroundedGenerator
        from schemas import PipelineTelemetry, RAGResponseBundle, RAGTriadScorecard
    except (ImportError, AttributeError):
        import importlib.util
        _p10_dir = Path(__file__).resolve().parent
        def _load_p10(name):
            _p = _p10_dir / f"{name}.py"
            _sp = importlib.util.spec_from_file_location(f"_p10_{name}", str(_p))
            _m = importlib.util.module_from_spec(_sp)
            _sp.loader.exec_module(_m)
            return _m

        GenerationConfig = _load_p10("config").GenerationConfig
        RAGTriadEvaluator = _load_p10("evaluator").RAGTriadEvaluator
        GroundedGenerator = _load_p10("generator").GroundedGenerator
        _m_sch = _load_p10("schemas")
        PipelineTelemetry = _m_sch.PipelineTelemetry
        RAGResponseBundle = _m_sch.RAGResponseBundle
        RAGTriadScorecard = _m_sch.RAGTriadScorecard

logger = logging.getLogger(__name__)

# Directory references for upstream online phases
_ONLINE_DIR = Path(__file__).resolve().parent.parent
_PHASE7_DIR = _ONLINE_DIR / "phase7(queryoptimization)"
_PHASE8_DIR = _ONLINE_DIR / "phase8(hybridretrieval)"
_PHASE9_DIR = _ONLINE_DIR / "phase9(crossencoderre-contextbudg)"


def _load_module(module_name: str, file_path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RAGSession:
    """
    Stateful conversational chat session managing multi-turn context
    and executing the full 4-stage online RAG pipeline.
    """

    def __init__(
        self,
        tenant_id: str,
        config: Optional[GenerationConfig] = None,
    ) -> None:
        self.tenant_id = tenant_id
        self.config = config or GenerationConfig()
        self.chat_history: List[Dict[str, str]] = []

        # Initialize Phase 10 components
        self.generator = GroundedGenerator(config=self.config)
        self.evaluator = RAGTriadEvaluator(config=self.config)

        # Lazy load upstream modules to isolate dependencies
        self._p7 = _load_module("p7_opt", _PHASE7_DIR / "optimizer.py")
        self._p8 = _load_module("p8_ret", _PHASE8_DIR / "retriever.py")
        self._p9 = _load_module("p9_eng", _PHASE9_DIR / "engine.py")

    def chat(
        self,
        message: str,
        tenant_id: Optional[str] = None,
        max_context_tokens: int = 2500,
        top_k: int = 20,
        top_n: int = 5,
        score_threshold: float = 0.0001,
        stream: bool = False,
    ) -> RAGResponseBundle:
        """
        Executes end-to-end question answering through all 4 online phases.
        """
        t_total_start = time.perf_counter()
        active_tenant = tenant_id or self.tenant_id

        telemetry = PipelineTelemetry()

        # =====================================================================
        # PHASE 7: QUERY UNDERSTANDING & OPTIMIZATION
        # =====================================================================
        t0 = time.perf_counter()
        opt_bundle = self._p7.optimize_query(
            user_query=message,
            chat_history=self.chat_history,
            tenant_id=active_tenant,
        )
        telemetry.optimizer_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Check Short-Circuit Bypass (Chitchat / Out of Scope)
        if opt_bundle.is_short_circuit():
            telemetry.total_latency_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
            answer_text = opt_bundle.direct_response or "Hello! How can I assist you today?"

            # Record history
            self.chat_history.append({"role": "user", "content": message})
            self.chat_history.append({"role": "assistant", "content": answer_text})

            return RAGResponseBundle(
                answer=answer_text,
                citations=[],
                is_refusal=False,
                evaluation=RAGTriadScorecard(
                    faithfulness_score=1.0,
                    answer_relevance_score=1.0,
                    context_relevance_score=1.0,
                    passed_quality_gate=True,
                    reasoning="Bypassed retrieval via Phase 7 intent short-circuit.",
                ),
                telemetry=telemetry,
            )

        # =====================================================================
        # PHASE 8: HYBRID RETRIEVAL (DENSE + BM25 + RRF)
        # =====================================================================
        t0 = time.perf_counter()
        retrieved_candidates = self._p8.retrieve(
            query_bundle=opt_bundle,
            top_k=top_k,
            rrf_k=60,
        )
        telemetry.retrieval_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # =====================================================================
        # PHASE 9: CROSS-ENCODER RERANKING & DYNAMIC TOKEN BUDGETING
        # =====================================================================
        t0 = time.perf_counter()
        context_bundle = self._p9.rerank_and_assemble(
            query=opt_bundle.rewritten_query,
            candidates=retrieved_candidates,
            max_context_tokens=max_context_tokens,
            top_n=top_n,
            score_threshold=score_threshold,
        )
        telemetry.rerank_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # =====================================================================
        # PHASE 10: GROUNDED GENERATION & RAG TRIAD EVALUATION
        # =====================================================================
        t0 = time.perf_counter()
        answer, citations, is_refusal, gen_lat = self.generator.generate(
            query=opt_bundle.rewritten_query,
            context_bundle=context_bundle,
            chat_history=self.chat_history,
        )
        telemetry.generation_latency_ms = gen_lat

        # Automated Quality Gate Assessment
        scorecard, eval_lat = self.evaluator.evaluate(
            query=opt_bundle.rewritten_query,
            assembled_context=context_bundle.assembled_context,
            answer=answer,
            is_refusal=is_refusal,
        )
        telemetry.eval_latency_ms = eval_lat
        telemetry.total_latency_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)

        # Update Conversation State
        self.chat_history.append({"role": "user", "content": message})
        self.chat_history.append({"role": "assistant", "content": answer})

        return RAGResponseBundle(
            answer=answer,
            citations=citations,
            is_refusal=is_refusal,
            evaluation=scorecard,
            telemetry=telemetry,
        )

    def chat_stream(
        self,
        message: str,
        tenant_id: Optional[str] = None,
        max_context_tokens: int = 2500,
        top_k: int = 20,
        top_n: int = 5,
        score_threshold: float = 0.0001,
    ) -> Generator[str, None, None]:
        """
        Executes query through Phase 7, 8, 9, and yields Phase 10 tokens asynchronously.
        """
        active_tenant = tenant_id or self.tenant_id

        # Phase 7: Query Understanding & Optimization
        opt_bundle = self._p7.optimize_query(
            user_query=message,
            chat_history=self.chat_history,
            tenant_id=active_tenant,
        )

        if opt_bundle.is_short_circuit():
            resp = opt_bundle.direct_response or "Hello! How can I assist you today?"
            self.chat_history.append({"role": "user", "content": message})
            self.chat_history.append({"role": "assistant", "content": resp})
            yield resp
            return

        # Phase 8: Hybrid Retrieval
        retrieved_candidates = self._p8.retrieve(
            query_bundle=opt_bundle,
            top_k=top_k,
            rrf_k=60,
        )

        # Phase 9: Cross-Encoder Reranking & Dynamic Token Budgeting
        context_bundle = self._p9.rerank_and_assemble(
            query=opt_bundle.rewritten_query,
            candidates=retrieved_candidates,
            max_context_tokens=max_context_tokens,
            top_n=top_n,
            score_threshold=score_threshold,
        )

        # Phase 10: Stream Grounded Tokens
        full_response = []
        for token in self.generator.generate_stream(
            query=opt_bundle.rewritten_query,
            context_bundle=context_bundle,
            chat_history=self.chat_history,
        ):
            full_response.append(token)
            yield token

        # Record conversation history
        assembled = "".join(full_response)
        self.chat_history.append({"role": "user", "content": message})
        self.chat_history.append({"role": "assistant", "content": assembled})


class RAGPipeline:
    """
    Stateless functional pipeline runner.
    """

    @staticmethod
    def query(
        message: str,
        tenant_id: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        config: Optional[GenerationConfig] = None,
    ) -> RAGResponseBundle:
        session = RAGSession(tenant_id=tenant_id, config=config)
        if chat_history:
            session.chat_history = list(chat_history)
        return session.chat(message=message)
