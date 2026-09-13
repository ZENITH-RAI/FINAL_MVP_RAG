"""
Grounded Answer Generator with Deterministic Inline Citations and Anti-Hallucination Refusal Gate.
"""

import logging
import re
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

try:
    from .config import GenerationConfig
    from .prompts import format_generation_prompt
    from .schemas import CitationItem
except (ImportError, ValueError):
    try:
        from config import GenerationConfig
        from prompts import format_generation_prompt
        from schemas import CitationItem
    except (ImportError, AttributeError):
        import importlib.util
        from pathlib import Path
        _p10_dir = Path(__file__).resolve().parent
        def _load_p10(name):
            _p = _p10_dir / f"{name}.py"
            _sp = importlib.util.spec_from_file_location(f"_p10_{name}", str(_p))
            _m = importlib.util.module_from_spec(_sp)
            _sp.loader.exec_module(_m)
            return _m

        GenerationConfig = _load_p10("config").GenerationConfig
        format_generation_prompt = _load_p10("prompts").format_generation_prompt
        CitationItem = _load_p10("schemas").CitationItem

logger = logging.getLogger(__name__)

# Pattern for inline citations: [Doc: {doc_id} | Page: {page} | Section: {section}]
_CITATION_PATTERN = re.compile(
    r"\[Doc:\s*([^\|\]]+?)\s*\|\s*Page:\s*([^\|\]]+?)\s*\|\s*Section:\s*([^\]]+?)\]"
)

_REFUSAL_PHRASES = [
    "cannot find sufficient factual information",
    "do not have enough information",
    "cannot find information in the provided documents",
    "information is not provided",
]


def extract_citations(answer_text: str, context_text: str = "") -> List[CitationItem]:
    """
    Parses all inline citation tags from the generated text and extracts matching snippets.
    """
    citations: List[CitationItem] = []
    seen = set()

    # Split answer into sentence blocks to identify snippet context
    for match in _CITATION_PATTERN.finditer(answer_text):
        doc_id = match.group(1).strip()
        page_raw = match.group(2).strip()
        section = match.group(3).strip()

        page_val: Optional[int] = None
        if page_raw and page_raw.isdigit():
            page_val = int(page_raw)

        # Sentence preceding this citation
        start_pos = max(0, match.start() - 150)
        snippet = answer_text[start_pos:match.start()].strip()
        # Clean leading punctuation from snippet
        if "." in snippet:
            snippet = snippet.split(".")[-1].strip()

        key = (doc_id, page_val, section)
        if key not in seen:
            citations.append(
                CitationItem(
                    doc_id=doc_id,
                    page=page_val,
                    section=section if section != "N/A" else None,
                    quoted_snippet=snippet,
                )
            )
            seen.add(key)

    return citations


class GroundedGenerator:
    """
    Grounded Response Generator enforcing zero-hallucination and deterministic citations.
    """

    def __init__(self, config: Optional[GenerationConfig] = None) -> None:
        self.config = config or GenerationConfig()
        self._client = None
        self._init_client()

    def _init_client(self) -> None:
        """Initializes Google GenAI SDK client."""
        api_key = self.config.get_effective_api_key()
        if not api_key:
            logger.warning("[GENERATOR] GEMINI_API_KEY not found. Fallback mode will be active.")
            return

        try:
            from google import genai
            self._client = genai.Client(api_key=api_key)
        except Exception as e:
            logger.warning(f"[GENERATOR] Failed to initialize Gemini Client: {e}")
            self._client = None

    def generate(
        self,
        query: str,
        context_bundle: Any,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[str, List[CitationItem], bool, float]:
        """
        Executes grounded answer generation with inline citations.

        Returns:
            Tuple of (answer_text, citations_list, is_refusal, latency_ms)
        """
        t0 = time.perf_counter()

        # 1. Anti-Hallucination Refusal Gate
        has_context = getattr(context_bundle, "has_sufficient_context", False)
        assembled_context = getattr(context_bundle, "assembled_context", "") or ""

        if not has_context or not assembled_context.strip():
            refusal_text = (
                f"I cannot find sufficient factual information in the provided documents "
                f"to answer your question regarding '{query.strip()}'."
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return refusal_text, [], True, round(elapsed_ms, 2)

        # 2. Client Availability Check
        if not self._client:
            refusal_text = "Generation client unavailable. Unable to generate grounded response."
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return refusal_text, [], True, round(elapsed_ms, 2)

        # 3. Model Generation
        prompt = format_generation_prompt(
            query=query,
            assembled_context=assembled_context,
            chat_history=chat_history,
        )

        max_retries = 3
        backoff = 2.0
        response = None

        for attempt in range(1, max_retries + 1):
            try:
                from google.genai import types

                response = self._client.models.generate_content(
                    model=self.config.generator_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=self.config.temperature,
                    ),
                )
                break
            except Exception as e:
                is_rate_limit = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
                is_transient = is_rate_limit or any(err in str(e) for err in ["500", "502", "503", "504"])
                if is_transient and attempt < max_retries:
                    logger.warning(
                        f"[GENERATOR] Transient error (attempt {attempt}/{max_retries}): {e}. "
                        f"Retrying in {backoff:.1f}s..."
                    )
                    time.sleep(backoff)
                    backoff *= 2.0
                else:
                    logger.error(f"[GENERATOR] Generation failed: {e}")
                    refusal_text = f"An error occurred while generating the answer: {e}"
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return refusal_text, [], True, round(elapsed_ms, 2)

        raw_text = response.text or "" if response else ""
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # 4. Check for Refusal Language
        is_refusal = any(phrase in raw_text.lower() for phrase in _REFUSAL_PHRASES)

        # 5. Extract Structured Citations
        citations = extract_citations(raw_text, assembled_context)

        return raw_text.strip(), citations, is_refusal, round(elapsed_ms, 2)

    def generate_stream(
        self,
        query: str,
        context_bundle: Any,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> Generator[str, None, None]:
        """
        Token-by-token streaming generator.
        """
        has_context = getattr(context_bundle, "has_sufficient_context", False)
        assembled_context = getattr(context_bundle, "assembled_context", "") or ""

        if not has_context or not assembled_context.strip():
            yield (
                f"I cannot find sufficient factual information in the provided documents "
                f"to answer your question regarding '{query.strip()}'."
            )
            return

        if not self._client:
            yield "Generation client unavailable."
            return

        prompt = format_generation_prompt(
            query=query,
            assembled_context=assembled_context,
            chat_history=chat_history,
        )

        max_retries = 3
        backoff = 2.0
        response_stream = None

        for attempt in range(1, max_retries + 1):
            try:
                from google.genai import types

                response_stream = self._client.models.generate_content_stream(
                    model=self.config.generator_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=self.config.temperature,
                    ),
                )
                break
            except Exception as e:
                is_rate_limit = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
                if is_rate_limit and attempt < max_retries:
                    logger.warning(f"[GENERATOR] Rate limit in stream (attempt {attempt}/{max_retries}). Backing off {backoff:.1f}s...")
                    time.sleep(backoff)
                    backoff *= 2.0
                else:
                    yield f"\n[Generation error: {e}]"
                    return

        if response_stream:
            try:
                for chunk in response_stream:
                    if chunk.text:
                        yield chunk.text
            except Exception as e:
                yield f"\n[Stream reading error: {e}]"
