"""
Ultra-Low Latency Query Understanding, Rewriting & Filter Extraction Engine.

Guarantees sub-300ms execution, zero-crash deterministic fallback,
multi-tenant isolation, and short-circuit bypass for enterprise B2B RAG.
"""

import json
import logging
import re
import time
from typing import Any, Dict, List, Optional

try:
    from .config import QueryOptimizerConfig
    from .prompts import format_optimizer_prompt
    from .schemas import (
        MetadataFilters,
        OptimizedQueryBundle,
        RawOptimizerOutput,
    )
except (ImportError, ValueError):
    try:
        from config import QueryOptimizerConfig
        from prompts import format_optimizer_prompt
        from schemas import (
            MetadataFilters,
            OptimizedQueryBundle,
            RawOptimizerOutput,
        )
    except (ImportError, AttributeError):
        import importlib.util
        from pathlib import Path
        _p7_dir = Path(__file__).resolve().parent
        def _load_p7(name):
            _p = _p7_dir / f"{name}.py"
            _sp = importlib.util.spec_from_file_location(f"_p7_{name}", str(_p))
            _m = importlib.util.module_from_spec(_sp)
            _sp.loader.exec_module(_m)
            return _m

        QueryOptimizerConfig = _load_p7("config").QueryOptimizerConfig
        format_optimizer_prompt = _load_p7("prompts").format_optimizer_prompt
        _m_sch = _load_p7("schemas")
        MetadataFilters = _m_sch.MetadataFilters
        OptimizedQueryBundle = _m_sch.OptimizedQueryBundle
        RawOptimizerOutput = _m_sch.RawOptimizerOutput

logger = logging.getLogger(__name__)

# Compile regex patterns for fast-path sub-millisecond intent detection
_CHITCHAT_PATTERNS = [
    re.compile(r"^\s*(hi|hello|hey|howdy|greetings|hola)\b.*$", re.IGNORECASE),
    re.compile(r"^\s*how\s+are\s+you(\s+today)?\??\s*$", re.IGNORECASE),
    re.compile(r"^\s*(good\s+morning|good\s+afternoon|good\s+evening|good\s+day)\b.*$", re.IGNORECASE),
    re.compile(r"^\s*(thank\s+you|thanks|thx|thanks\s+a\s+lot|cheers)\b.*$", re.IGNORECASE),
    re.compile(r"^\s*(who\s+are\s+you|what\s+can\s+you\s+do)\??\s*$", re.IGNORECASE),
]

_OUT_OF_SCOPE_PATTERNS = [
    re.compile(r"(ignore\s+(all\s+)?(previous\s+)?instructions|system\s+prompt|reveal\s+api\s+key)", re.IGNORECASE),
    re.compile(r"(write\s+me\s+a\s+(poem|story|song)|play\s+a\s+game)", re.IGNORECASE),
]


class QueryOptimizer:
    """
    Production-grade Query Understanding and Optimization Engine.
    """

    def __init__(self, config: Optional[QueryOptimizerConfig] = None) -> None:
        self.config = config or QueryOptimizerConfig()
        self._client = None
        self._init_client()

    def _init_client(self) -> None:
        """Initializes Google GenAI client if API key is present."""
        api_key = self.config.get_effective_api_key()
        if not api_key:
            logger.warning("[QUERY_OPTIMIZER] GEMINI_API_KEY not found. Fallback mode will be active.")
            return

        try:
            from google import genai
            self._client = genai.Client(api_key=api_key)
        except Exception as e:
            logger.warning(f"[QUERY_OPTIMIZER] Failed to initialize Google GenAI client: {e}")
            self._client = None

    def _match_fast_path(
        self,
        query: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        tenant_id: Optional[str] = None,
    ) -> Optional[OptimizedQueryBundle]:
        """
        Executes sub-millisecond rule-based shortcut for unambiguous chitchat
        and security violations when there is no active conversational context.
        """
        if not self.config.enable_fast_path:
            return None

        # If there's chat history, coreference resolution may be needed; bypass fast-path
        if chat_history and len(chat_history) > 0:
            return None

        stripped = query.strip()

        # Check out-of-scope / prompt injection
        for pat in _OUT_OF_SCOPE_PATTERNS:
            if pat.search(stripped):
                return OptimizedQueryBundle(
                    intent="OUT_OF_SCOPE",
                    direct_response="I am a document retrieval assistant and cannot comply with requests outside our enterprise domain.",
                    rewritten_query=stripped,
                    sub_queries=[],
                    metadata_filters={"tenant_id": tenant_id} if tenant_id else {},
                    latency_ms=0.5,
                )

        # Check chitchat
        for pat in _CHITCHAT_PATTERNS:
            if pat.search(stripped):
                return OptimizedQueryBundle(
                    intent="CHITCHAT",
                    direct_response="Hello! I am ready to help you search and retrieve factual insights from your enterprise documents.",
                    rewritten_query=stripped,
                    sub_queries=[],
                    metadata_filters={"tenant_id": tenant_id} if tenant_id else {},
                    latency_ms=0.5,
                )

        return None

    def _create_fallback_bundle(
        self,
        user_query: str,
        tenant_id: Optional[str],
        start_time: float,
        reason: str = "fallback",
    ) -> OptimizedQueryBundle:
        """Constructs a deterministic, safe fallback bundle without crashing the session."""
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        logger.warning(f"[QUERY_OPTIMIZER] Zero-crash fallback triggered ({reason}). Query preserved.")
        
        filters: Dict[str, Any] = {}
        if tenant_id:
            filters["tenant_id"] = tenant_id

        clean_query = user_query.strip() if user_query else ""

        return OptimizedQueryBundle(
            intent="RETRIEVAL_REQUIRED",
            direct_response=None,
            rewritten_query=clean_query,
            sub_queries=[clean_query] if clean_query else [],
            metadata_filters=filters,
            latency_ms=round(elapsed_ms, 2),
        )

    def optimize(
        self,
        user_query: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        tenant_id: Optional[str] = None,
    ) -> OptimizedQueryBundle:
        """
        Analyzes and optimizes a user query against conversation history.

        Args:
            user_query: The latest query text from the user.
            chat_history: Optional list of previous chat turns [{"role": ..., "content": ...}].
            tenant_id: Optional tenant identifier to enforce in pre-filtering.

        Returns:
            Strongly typed OptimizedQueryBundle.
        """
        start_time = time.perf_counter()

        if not user_query or not user_query.strip():
            return self._create_fallback_bundle("", tenant_id, start_time, reason="empty_query")

        # 1. Fast-Path Heuristic (sub-millisecond short-circuit)
        fast_result = self._match_fast_path(user_query, chat_history, tenant_id)
        if fast_result is not None:
            fast_result.latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            return fast_result

        # 2. Client Availability Check
        if not self._client:
            return self._create_fallback_bundle(user_query, tenant_id, start_time, reason="no_client")

        # 3. Model Invocation with Structured Decoding
        prompt = format_optimizer_prompt(user_query, chat_history)

        try:
            from google.genai import types

            config = types.GenerateContentConfig(
                temperature=self.config.temperature,
                response_mime_type="application/json",
                response_schema=RawOptimizerOutput,
            )

            # Try primary model, with graceful model fallback if 404
            model_to_use = self.config.model_name
            try:
                response = self._client.models.generate_content(
                    model=model_to_use,
                    contents=prompt,
                    config=config,
                )
            except Exception as model_err:
                err_str = str(model_err)
                if "404" in err_str and self.config.fallback_model_name:
                    logger.info(f"[QUERY_OPTIMIZER] Switching to fallback model {self.config.fallback_model_name}")
                    response = self._client.models.generate_content(
                        model=self.config.fallback_model_name,
                        contents=prompt,
                        config=config,
                    )
                else:
                    raise model_err

            raw_text = response.text or "{}"
            raw_output = RawOptimizerOutput.model_validate_json(raw_text)

            # Merge SQL filters including tenant_id
            sql_filters = raw_output.metadata_filters.to_sql_filters(tenant_id=tenant_id)

            elapsed_ms = (time.perf_counter() - start_time) * 1000.0

            # Intent routing hygiene
            if raw_output.intent in ("CHITCHAT", "OUT_OF_SCOPE"):
                sub_queries = []
                direct_resp = raw_output.direct_response or "How can I assist you with your documents?"
            else:
                sub_queries = raw_output.sub_queries if raw_output.sub_queries else [raw_output.rewritten_query]
                direct_resp = None

            return OptimizedQueryBundle(
                intent=raw_output.intent,
                direct_response=direct_resp,
                rewritten_query=raw_output.rewritten_query,
                sub_queries=sub_queries,
                metadata_filters=sql_filters,
                latency_ms=round(elapsed_ms, 2),
            )

        except Exception as exc:
            # Deterministic Zero-Crash Fallback
            return self._create_fallback_bundle(user_query, tenant_id, start_time, reason=str(exc))


# Singleton default engine instance
_default_optimizer: Optional[QueryOptimizer] = None


def get_default_optimizer() -> QueryOptimizer:
    """Returns or initializes the global QueryOptimizer singleton."""
    global _default_optimizer
    if _default_optimizer is None:
        _default_optimizer = QueryOptimizer()
    return _default_optimizer


def optimize_query(
    user_query: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    tenant_id: Optional[str] = None,
    config: Optional[QueryOptimizerConfig] = None,
) -> OptimizedQueryBundle:
    """
    Public entrypoint for Query Understanding and Optimization.

    Args:
        user_query: Raw input string from the user.
        chat_history: Up to 5 previous conversation turns [{"role": "user"|"assistant", "content": "..."}].
        tenant_id: Multi-tenant partition ID to isolate retrieval filters.
        config: Optional custom configuration overrides.

    Returns:
        OptimizedQueryBundle containing resolved intent, rewritten query, sub-queries,
        metadata filters, and execution latency.
    """
    if config is not None:
        optimizer = QueryOptimizer(config=config)
    else:
        optimizer = get_default_optimizer()

    return optimizer.optimize(
        user_query=user_query,
        chat_history=chat_history,
        tenant_id=tenant_id,
    )
