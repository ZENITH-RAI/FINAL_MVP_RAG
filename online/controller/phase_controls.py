"""
Master Dynamic Controls for All Online RAG Pipeline Phases (Phases 7 to 10).

Allows modifying, validating, saving, and loading all configurable hyperparameters,
token budgets, model selections, RRF constants, and evaluation quality thresholds
across Phase 7 (Optimizer), Phase 8 (Hybrid Retrieval), Phase 9 (Reranking & Context Assembly),
and Phase 10 (Grounded Generation & RAG Triad Evaluation).
"""

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class Phase7Controls:
    """Controls and settings for Phase 7: Query Understanding, Rewriting & Optimization."""
    model_name: str = "gemini-3.5-flash-lite"            # Fast query optimizer LLM
    fallback_model_name: str = "gemini-flash-lite-latest"
    temperature: float = 0.0                             # Deterministic routing & JSON extraction
    timeout_seconds: float = 1.5                         # Sub-300ms SLA safeguard
    max_retries: int = 1                                 # Minimal retries for low latency
    enable_fast_path: bool = True                        # Bypass LLM for basic greetings (<1ms)
    lru_cache_size: int = 1024                           # In-memory LRU cache capacity
    max_history_turns: int = 5                           # Conversational coreference context window


@dataclass
class Phase8Controls:
    """Controls and settings for Phase 8: Enterprise Hybrid Retrieval (Dense + Sparse + RRF)."""
    database_engine: str = "postgresql"                  # ACID storage engine
    database_name: str = "Ragstore"
    table_name: str = "document_chunks"
    embedding_model: str = "models/gemini-embedding-001" # Verified Google Gemini embedding model
    embedding_dimension: int = 768                       # Vector dimensionality (pgvector vector(768))
    task_type: str = "RETRIEVAL_QUERY"                   # Query embedding task type
    distance_metric: str = "vector_cosine_ops"           # Cosine distance (<=>)
    hnsw_ef_search: int = 100                            # Query-time exploration depth
    candidate_pool_size: int = 50                        # Overfetch count per channel
    top_k: int = 20                                      # Number of fused candidates passed to reranker
    rrf_k: int = 60                                      # Cormack Reciprocal Rank Fusion constant
    default_tenant_id: str = "nepal_ai_corp"             # Multi-tenant isolation scope


@dataclass
class Phase9Controls:
    """Controls and settings for Phase 9: Cross-Encoder Reranker & Context Token Budgeting."""
    reranker_model: str = "ms-marco-MiniLM-L-12-v2"      # Zero-GPU ONNX cross-encoder
    cache_dir: str = "model_cache"                       # Local directory for ONNX model cache
    default_top_n: int = 5                               # Max admitted chunks into prompt
    default_max_context_tokens: int = 2500               # Dynamic context token budget ceiling
    default_score_threshold: float = 0.0001              # Cross-encoder relevance floor
    min_relevance_score: float = 0.00005                 # Anti-hallucination minimum top score
    min_tokens: int = 50                                 # Minimum tokens required for sufficiency


@dataclass
class CacheControls:
    """Controls and settings for Phase 6.9: PostgreSQL Semantic Pre-Retrieval Caching."""
    enabled: bool = True
    similarity_threshold: float = 0.95           # Cosine similarity threshold for semantic hit
    ttl_seconds: int = 86400                     # Cache entry TTL in seconds (24h)
    cache_refusals: bool = False                 # Never cache refusals


@dataclass
class Phase10Controls:
    """Controls and settings for Phase 10: Grounded Generation & RAG Triad Evaluation."""
    generator_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_GENERATION_MODEL", "gemini-3.6-flash")
    )
    eval_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_EVAL_MODEL", "gemini-3.6-flash")
    )
    temperature: float = 0.0                             # Zero-temperature for grounded generation
    faithfulness_threshold: float = 0.90                 # Faithfulness quality gate (>= 90% claims supported)
    answer_relevance_threshold: float = 0.85             # Answer relevance quality gate
    context_relevance_threshold: float = 0.40            # Context chunk efficiency quality gate
    enable_evaluation: bool = True                       # Toggle online RAG Triad scorecard audit
    default_refusal_message: str = (
        "I cannot find sufficient factual information in the provided documents to answer your question regarding {topic}."
    )
    citation_format: str = "inline_bracket"              # "[Doc: {doc_id} | Page: {page} | Section: {section}]"


@dataclass
class OnlinePipelineController:
    """
    Master Control Center managing configurations across all 4 Online RAG phases.
    Provides validation, JSON serialization/deserialization, and runtime factory methods.
    """
    cache: CacheControls = field(default_factory=CacheControls)
    phase7: Phase7Controls = field(default_factory=Phase7Controls)
    phase8: Phase8Controls = field(default_factory=Phase8Controls)
    phase9: Phase9Controls = field(default_factory=Phase9Controls)
    phase10: Phase10Controls = field(default_factory=Phase10Controls)

    def validate_cross_phase_constraints(self) -> List[str]:
        """
        Validates cross-phase architectural compatibility.
        Returns a list of error strings, or an empty list if 100% valid.
        """
        errors = []

        # Constraint: Cache similarity threshold must be between 0.0 and 1.0
        if not (0.0 <= self.cache.similarity_threshold <= 1.0):
            errors.append(f"Invalid Cache Control: similarity_threshold ({self.cache.similarity_threshold}) must be in [0.0, 1.0].")


        # Constraint 1: Retrieval top_k must be >= Reranker top_n
        if self.phase8.top_k < self.phase9.default_top_n:
            errors.append(
                f"Candidate Starvation: Phase 8 top_k ({self.phase8.top_k}) is smaller than "
                f"Phase 9 default_top_n ({self.phase9.default_top_n})! Reranker cannot admit more chunks than retrieved."
            )

        # Constraint 2: Candidate pool size must be >= top_k
        if self.phase8.candidate_pool_size < self.phase8.top_k:
            errors.append(
                f"Pool Size Conflict: Phase 8 candidate_pool_size ({self.phase8.candidate_pool_size}) "
                f"must be >= Phase 8 top_k ({self.phase8.top_k})."
            )

        # Constraint 3: Reranker cutoff must be >= Sufficiency minimum score
        if self.phase9.default_score_threshold < self.phase9.min_relevance_score:
            errors.append(
                f"Relevance Threshold Inconsistency: Phase 9 default_score_threshold ({self.phase9.default_score_threshold}) "
                f"cannot be less than min_relevance_score ({self.phase9.min_relevance_score})."
            )

        # Constraint 4: Context token budget must be in a healthy bounds (100 to 128,000)
        if not (100 <= self.phase9.default_max_context_tokens <= 128000):
            errors.append(
                f"Invalid Token Budget: Phase 9 default_max_context_tokens ({self.phase9.default_max_context_tokens}) "
                f"must be between 100 and 128,000 tokens."
            )

        # Constraint 5: Quality gate thresholds must be within [0.0, 1.0]
        for name, val in [
            ("faithfulness_threshold", self.phase10.faithfulness_threshold),
            ("answer_relevance_threshold", self.phase10.answer_relevance_threshold),
            ("context_relevance_threshold", self.phase10.context_relevance_threshold),
        ]:
            if not (0.0 <= val <= 1.0):
                errors.append(f"Invalid Quality Gate: Phase 10 {name} ({val}) must be in [0.0, 1.0].")

        # Constraint 6: Multi-tenant scope must not be blank
        if not self.phase8.default_tenant_id.strip():
            errors.append("Tenant Security Violation: Phase 8 default_tenant_id cannot be blank!")

        return errors

    def to_dict(self) -> Dict[str, Any]:
        """Converts complete online pipeline configuration to a clean nested dictionary."""
        return asdict(self)

    def save_to_json(self, file_path: str) -> None:
        """Saves current online configuration to a JSON file after strict validation."""
        errors = self.validate_cross_phase_constraints()
        if errors:
            raise ValueError(f"Online configuration validation failed: {'; '.join(errors)}")

        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"[SUCCESS] Online pipeline controls saved to: {path}")

    @classmethod
    def load_from_json(cls, file_path: str) -> "OnlinePipelineController":
        """Loads and validates online configuration from a JSON file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        controller = cls(
            cache=CacheControls(**data.get("cache", {})),
            phase7=Phase7Controls(**data.get("phase7", {})),
            phase8=Phase8Controls(**data.get("phase8", {})),
            phase9=Phase9Controls(**data.get("phase9", {})),
            phase10=Phase10Controls(**data.get("phase10", {})),
        )

        errors = controller.validate_cross_phase_constraints()
        if errors:
            raise ValueError(f"Loaded online configuration is invalid: {'; '.join(errors)}")

        return controller

    def create_session(
        self,
        tenant_id: Optional[str] = None,
        session_id: Optional[str] = None,
        principal_id: Optional[str] = None,
        session_store: Optional[Any] = None,
    ):
        """
        Instantiates a fully wired, stateful RAGSession pre-configured with this controller's settings.
        """
        _repo_root = Path(__file__).resolve().parents[2]
        if str(_repo_root) not in sys.path:
            sys.path.insert(0, str(_repo_root))

        try:
            from online.phase10.config import GenerationConfig
            from online.phase10.pipeline import RAGSession
        except ImportError:
            from phase10.config import GenerationConfig
            from phase10.pipeline import RAGSession

        active_tenant = tenant_id or self.phase8.default_tenant_id
        gen_config = GenerationConfig(
            generator_model=self.phase10.generator_model,
            eval_model=self.phase10.eval_model,
            temperature=self.phase10.temperature,
            faithfulness_threshold=self.phase10.faithfulness_threshold,
            answer_relevance_threshold=self.phase10.answer_relevance_threshold,
            context_relevance_threshold=self.phase10.context_relevance_threshold,
            enable_evaluation=self.phase10.enable_evaluation,
        )

        session = RAGSession(
            tenant_id=active_tenant,
            config=gen_config,
            session_id=session_id,
            principal_id=principal_id,
            session_store=session_store,
        )

        # Wrap session.chat to default to the controller's exact phase 8 & 9 parameters
        original_chat = session.chat

        def configured_chat(
            message: str,
            tenant_id: Optional[str] = None,
            principal_id: Optional[str] = None,
            max_context_tokens: Optional[int] = None,
            top_k: Optional[int] = None,
            top_n: Optional[int] = None,
            score_threshold: Optional[float] = None,
            stream: bool = False,
            request_id: Optional[str] = None,
            cache_enabled: Optional[bool] = None,
            bypass_cache: bool = False,
        ):
            c_enabled = cache_enabled if cache_enabled is not None else getattr(self.cache, "enabled", True)
            return original_chat(
                message=message,
                tenant_id=tenant_id or active_tenant,
                principal_id=principal_id,
                max_context_tokens=max_context_tokens or self.phase9.default_max_context_tokens,
                top_k=top_k or self.phase8.top_k,
                top_n=top_n or self.phase9.default_top_n,
                score_threshold=score_threshold or self.phase9.default_score_threshold,
                stream=stream,
                request_id=request_id,
                cache_enabled=c_enabled,
                bypass_cache=bypass_cache,
            )

        session.chat = configured_chat  # type: ignore
        return session

    def execute_query(
        self,
        message: str,
        tenant_id: Optional[str] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ):
        """
        Runs an end-to-end query through the configured online pipeline.
        """
        session = self.create_session(tenant_id=tenant_id)
        if chat_history:
            session.chat_history = list(chat_history)
        return session.chat(message=message)

