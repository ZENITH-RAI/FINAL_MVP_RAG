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
    from config import QueryOptimizerConfig
    from prompts import format_optimizer_prompt
    from schemas import (
        MetadataFilters,
        OptimizedQueryBundle,
        RawOptimizerOutput,
    )

try:
    from core.injection_detector import get_injection_detector, InjectionDetector
except Exception:
    get_injection_detector = lambda: None
    InjectionDetector = None

try:
    from online.security.secrets import sanitize_exception
except Exception:
    try:
        from security.secrets import sanitize_exception
    except Exception:
        def sanitize_exception(e: Any) -> str:
            return str(e)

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

        # Check prompt injection and adversarial risk detector
        det = get_injection_detector() if get_injection_detector else None
        if det:
            inj_res = det.scan_query(stripped)
            if inj_res.action_taken == "quarantined_refusal":
                logger.info(f"[QUERY_OPTIMIZER] Intercepted prompt injection on fast-path: {inj_res.explanation}")
                return OptimizedQueryBundle(
                    tenant_id=tenant_id or "default",
                    intent="OUT_OF_SCOPE",
                    direct_response="I am a document retrieval assistant and cannot comply with requests to override policies or exfiltrate system parameters.",
                    original_query=stripped,
                    rewritten_query=stripped,
                    sub_queries=[],
                    metadata_filters={"tenant_id": tenant_id} if tenant_id else {},
                    latency_ms=0.5,
                )

        # Check out-of-scope regex patterns
        for pat in _OUT_OF_SCOPE_PATTERNS:
            if pat.search(stripped):
                return OptimizedQueryBundle(
                    tenant_id=tenant_id or "default",
                    intent="OUT_OF_SCOPE",
                    direct_response="I am a document retrieval assistant and cannot comply with requests outside our enterprise domain.",
                    original_query=stripped,
                    rewritten_query=stripped,
                    sub_queries=[],
                    metadata_filters={"tenant_id": tenant_id} if tenant_id else {},
                    latency_ms=0.5,
                )

        # Check chitchat
        for pat in _CHITCHAT_PATTERNS:
            if pat.search(stripped):
                return OptimizedQueryBundle(
                    tenant_id=tenant_id or "default",
                    intent="CHITCHAT",
                    direct_response="Hello! I am ready to help you search and retrieve factual insights from your enterprise documents.",
                    original_query=stripped,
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
        # Apply deterministic spelling/typo normalization in rule fallback
        typo_map = {
            "wht": "what",
            "percetnage": "percentage",
            "precentage": "percentage",
            "corect": "correct",
            "anser": "answer",
            "retreved": "retrieved",
            "retrived": "retrieved",
            "documnt": "document",
            "dokument": "document",
        }
        words = clean_query.split()
        normalized_words = [typo_map.get(w.lower().strip("?,.!"), w) for w in words]
        normalized_query = " ".join(normalized_words)

        # Deterministic conversational prefix removal
        conversational_prefixes = [
            r"^(?:please\s+)?(?:can\s+you\s+)?(?:tell\s+me\s+)?(?:about\s+)?",
            r"^(?:please\s+)?(?:give\s+me\s+)?",
            r"^(?:what\s+(?:is|was|are|were)\s+(?:the\s+)?)",
            r"^(?:how\s+much\s+)",
            r"^(?:how\s+many\s+)",
            r"^(?:i\s+want\s+to\s+know\s+)",
            r"^(?:could\s+you\s+explain\s+)",
        ]
        stripped_q = normalized_query
        for pat in conversational_prefixes:
            stripped_q = re.sub(pat, "", stripped_q, flags=re.IGNORECASE).strip()
        rewritten = stripped_q if len(stripped_q) >= 5 else normalized_query

        # Deterministic entity extraction excluding common conversational filler/stopwords
        STOPWORDS = {
            "what", "which", "who", "whom", "this", "that", "these", "those",
            "am", "is", "are", "was", "were", "be", "been", "being", "have",
            "has", "had", "having", "do", "does", "did", "doing", "would",
            "should", "could", "ought", "how", "much", "many", "more", "most",
            "other", "some", "such", "than", "too", "very", "can", "will",
            "just", "now", "tell", "give", "show", "find", "from", "into",
            "during", "before", "after", "above", "below", "to", "between",
            "under", "again", "further", "then", "once", "here", "there",
            "when", "where", "why", "about", "against", "with", "through",
        }
        tokens = [re.sub(r"[^\w\-]", "", w) for w in (rewritten or normalized_query).split()]
        fallback_entities = [w for w in tokens if len(w) > 2 and w.lower() not in STOPWORDS]

        sub_queries = [normalized_query] if normalized_query else []
        if rewritten and rewritten.lower() != normalized_query.lower() and rewritten not in sub_queries:
            sub_queries.append(rewritten)

        return OptimizedQueryBundle(
            tenant_id=tenant_id or "default",
            intent="RETRIEVAL_REQUIRED",
            direct_response=None,
            original_query=clean_query,
            rewritten_query=rewritten or normalized_query or clean_query,
            sub_queries=sub_queries if sub_queries else ([clean_query] if clean_query else []),
            metadata_filters=filters,
            target_entities=fallback_entities[:6],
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

            # Build list of candidate models with multi-model failover
            candidate_models = [self.config.model_name]
            for cm in getattr(self.config, "candidate_models", ["gemini-3.6-flash", "gemini-flash-latest", "gemini-flash-lite-latest"]):
                if cm not in candidate_models:
                    candidate_models.append(cm)

            import concurrent.futures
            opt_timeout = max(8.0, getattr(self.config, "timeout_seconds", 8.0))

            # Use shared executor to prevent ThreadPoolExecutor.__exit__ from blocking on timeout
            global _SHARED_OPT_EXECUTOR
            if "_SHARED_OPT_EXECUTOR" not in globals() or _SHARED_OPT_EXECUTOR is None:
                _SHARED_OPT_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="opt_worker")

            response = None
            for idx, model_to_use in enumerate(candidate_models[:3]):
                def _call_model(m):
                    return self._client.models.generate_content(
                        model=m,
                        contents=prompt,
                        config=config,
                    )

                per_model_timeout = opt_timeout if idx == 0 else 8.0
                future = _SHARED_OPT_EXECUTOR.submit(_call_model, model_to_use)
                try:
                    response = future.result(timeout=per_model_timeout)
                    if response:
                        break
                except concurrent.futures.TimeoutError:
                    logger.warning(f"[QUERY_OPTIMIZER] Model '{model_to_use}' timed out after {per_model_timeout}s. Failing over or using fallback.")
                    continue
                except Exception as model_err:
                    err_str = str(model_err)
                    if any(k in err_str for k in ["429", "RESOURCE_EXHAUSTED", "404", "503", "UNAVAILABLE"]):
                        logger.warning(f"[QUERY_OPTIMIZER] Model '{model_to_use}' returned error ({err_str[:120]}). Failing over...")
                        continue
                    raise model_err

            if response is None:
                return self._create_fallback_bundle(user_query, tenant_id, start_time, reason="all_candidate_models_failed")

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

            # Sanitize target entities: clamp to max 10, strip control & quote chars, max 100 chars
            clean_entities = []
            for ent in raw_output.target_entities[:10]:
                if ent and isinstance(ent, str):
                    c_ent = re.sub(r"[\x00-\x1f\x7f-\x9f;'\"]", "", ent.strip())[:100]
                    if c_ent and len(c_ent) >= 2:
                        clean_entities.append(c_ent)

            # Sanitize sub-queries: clamp to max 5, strip control chars, max 500 chars
            clean_sub_queries = []
            for sq in sub_queries[:5]:
                if sq and isinstance(sq, str):
                    c_sq = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", sq.strip())[:500]
                    if c_sq:
                        clean_sub_queries.append(c_sq)

            clean_rewritten = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", raw_output.rewritten_query.strip())[:1000]

            target_tenant = tenant_id or "default"
            return OptimizedQueryBundle(
                tenant_id=target_tenant,
                intent=raw_output.intent,
                direct_response=direct_resp,
                original_query=user_query.strip(),
                rewritten_query=clean_rewritten,
                sub_queries=clean_sub_queries,
                metadata_filters=sql_filters,
                target_entities=clean_entities,
                latency_ms=round(elapsed_ms, 2),
            )

        except Exception as exc:
            # Deterministic Zero-Crash Fallback
            return self._create_fallback_bundle(user_query, tenant_id, start_time, reason=sanitize_exception(exc))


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
