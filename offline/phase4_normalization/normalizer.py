"""
Core Semantic Normalization Engine for Day 2.5 RAG Pipeline.

Transforms raw chunks (list[str]) into semantically normalized chunks (list[str])
improving context clarity and fixing extraction artifacts while strictly preserving
factual accuracy and structural integrity.
"""

import logging
import os
import re
import time
from typing import List, Optional

import dotenv

from .config import NormalizationConfig
from .prompts import SYSTEM_NORMALIZATION_PROMPT, USER_NORMALIZATION_TEMPLATE
from .rules import clean_extraction_artifacts, validate_normalization

logger = logging.getLogger(__name__)


def _get_gemini_client(api_key: Optional[str] = None):
    """Initializes the official Google Gemini SDK client."""
    dotenv.load_dotenv()
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        logger.warning("[NORMALIZER] GEMINI_API_KEY not found in environment or config.")
        return None

    try:
        from google import genai

        return genai.Client(api_key=key)
    except ImportError:
        logger.warning("[NORMALIZER] 'google-genai' package is not installed.")
        return None
    except Exception as e:
        logger.warning(f"[NORMALIZER] Failed to initialize Gemini Client: {e}")
        return None


def _clean_markdown_fence(text: str) -> str:
    """Strips accidental wrapping code fences from model response."""
    stripped = text.strip()
    if stripped.startswith("```markdown") and stripped.endswith("```"):
        return stripped[11:-3].strip()
    if stripped.startswith("```md") and stripped.endswith("```"):
        return stripped[5:-3].strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        # Ensure it wasn't an intended single code block
        inner = stripped[3:-3].strip()
        if not inner.startswith("python") and not inner.startswith("json"):
            return inner
    return stripped


_normalization_quota_exhausted: bool = False


def normalize_single_chunk(
    chunk_text: str,
    client: Optional[object],
    config: NormalizationConfig,
) -> str:
    """
    Normalizes a single chunk using deterministic cleaning and Gemini LLM.
    Guarantees fallback to original chunk text on any validation or API error.
    """
    global _normalization_quota_exhausted

    if not chunk_text or not chunk_text.strip():
        return chunk_text

    # 1. Deterministic pre-cleaning (OCR hyphens, excessive spaces)
    pre_cleaned = clean_extraction_artifacts(chunk_text) if config.clean_artifacts_first else chunk_text

    # If no client or quota already exhausted, return pre-cleaned chunk directly
    if client is None or _normalization_quota_exhausted:
        return pre_cleaned

    # 2. Prepare Gemini request
    from google.genai import types

    generation_config = types.GenerateContentConfig(
        temperature=config.temperature,
        system_instruction=SYSTEM_NORMALIZATION_PROMPT,
    )

    user_prompt = USER_NORMALIZATION_TEMPLATE.format(chunk_text=pre_cleaned)

    # 3. Request with exponential backoff retries
    for attempt in range(1, config.max_retries + 1):
        try:
            chat = client.chats.create(
                model=config.model_name,
                config=generation_config,
            )
            response = chat.send_message(user_prompt)

            if not response or not response.text:
                raise ValueError("Received empty response text from Gemini.")

            candidate = _clean_markdown_fence(response.text)

            # 4. Strict Validation
            is_valid, reason = validate_normalization(original=chunk_text, candidate=candidate)
            if is_valid:
                return candidate
            else:
                logger.warning(f"[VALIDATION FAILED] {reason} -> Falling back to original chunk.")
                return pre_cleaned

        except Exception as e:
            err_str = str(e)
            is_service_down = any(k in err_str for k in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "504", "404"))
            if is_service_down:
                _normalization_quota_exhausted = True
                logger.info(f"[NORMALIZER] API unavailable/quota exhausted ({err_str[:60]}). Fast fallback: applying deterministic rule-based normalization for all remaining chunks.")
                return pre_cleaned
            elif attempt < config.max_retries:
                time.sleep(config.retry_delay)
            else:
                logger.warning(f"[ERROR] Normalization failed after {config.max_retries} attempts: {e}. Falling back to pre-cleaned.")
                return pre_cleaned

    return pre_cleaned


def normalize_chunks(
    chunks: List[str],
    config: Optional[NormalizationConfig] = None,
) -> List[str]:
    """
    Day 2.5 Primary Public Function:
    Transforms raw chunks into semantically normalized chunks.

    Args:
        chunks: List of raw Markdown chunk strings from Day 2.
        config: Optional tuning parameters and API configuration.

    Returns:
        List of semantically normalized Markdown chunks.
        Guarantees len(output) == len(chunks) and preserves original ordering.
    """
    if chunks is None:
        return []
    if not isinstance(chunks, list):
        raise TypeError(f"Expected chunks to be a list, got {type(chunks).__name__}")
    if not chunks:
        return []

    cfg = config or NormalizationConfig()
    client = _get_gemini_client(api_key=cfg.api_key)

    normalized_list: List[str] = []

    for idx, raw_chunk in enumerate(chunks):
        chunk_str = raw_chunk if isinstance(raw_chunk, str) else str(raw_chunk)
        normalized = normalize_single_chunk(
            chunk_text=chunk_str,
            client=client,
            config=cfg,
        )
        normalized_list.append(normalized)

    return normalized_list
