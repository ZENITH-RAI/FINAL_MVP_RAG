"""
Deterministic Token Accounting & Chunk Distribution Analysis Module.

Provides configurable token counting, documented safety headroom budgeting,
deterministic fallback, and chunk size distribution analysis with limit violation flagging.
"""

import math
import re
from typing import Any, Callable, Dict, List, Optional, Union

# BPE regex approximation for deterministic fallback (zero external dependencies)
_FALLBACK_BPE_PATTERN = re.compile(
    r"'(?:[sdmt]|ll|ve|re)|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]|[a-zA-Z0-9]+|[^\s\w]|\s+",
    re.UNICODE,
)

# Optional tiktoken encoder cache
_TIKTOKEN_ENCODER = None
try:
    import tiktoken
    _TIKTOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
except Exception:
    _TIKTOKEN_ENCODER = None


def raw_token_count(text: str, custom_counter: Optional[Callable[[str], int]] = None) -> int:
    """
    Computes exact or high-fidelity token count for input text.
    Priority:
      1. custom_counter if passed
      2. tiktoken cl100k_base if available
      3. Deterministic regex BPE approximation
    """
    if not text:
        return 0

    if custom_counter is not None:
        return custom_counter(text)

    if _TIKTOKEN_ENCODER is not None:
        try:
            return len(_TIKTOKEN_ENCODER.encode(text, disallowed_special=()))
        except Exception:
            pass

    return len(_FALLBACK_BPE_PATTERN.findall(text))


def count_tokens(
    text: str,
    apply_headroom: bool = False,
    headroom_ratio: float = 1.15,
    custom_counter: Optional[Callable[[str], int]] = None,
) -> int:
    """
    Returns the token count of text.

    When apply_headroom is True:
      Applies a conservative headroom multiplier (default 1.15 / +15%) to prevent context
      budgeting overruns under differing tokenizer vocabularies (e.g. Gemini SentencePiece vs cl100k).
    """
    raw = raw_token_count(text, custom_counter=custom_counter)
    if not apply_headroom or raw == 0:
        return raw

    # Apply safety headroom
    safe = math.ceil(raw * headroom_ratio)
    return max(raw + 1, safe)


def analyze_chunk_distribution(
    chunks: List[Dict[str, Any]],
    max_token_limit: int = 512,
    headroom_ratio: float = 1.15,
) -> Dict[str, Any]:
    """
    Analyzes token sizes across a collection of chunk dictionaries.
    Flags chunks exceeding max_token_limit directly in their metadata.

    Expected chunk format:
      {"text": "...", "metadata": {...}}

    Returns:
      Summary dictionary containing total, min, max, mean, p50, p95, p99,
      and list of flagged chunk IDs exceeding max_token_limit.
    """
    if not chunks:
        return {
            "chunk_count": 0,
            "min_tokens": 0,
            "max_tokens": 0,
            "mean_tokens": 0.0,
            "p50_tokens": 0,
            "p95_tokens": 0,
            "p99_tokens": 0,
            "violations_count": 0,
            "violating_chunk_ids": [],
        }

    token_sizes: List[int] = []
    violating_ids: List[str] = []

    for idx, chunk in enumerate(chunks):
        meta = chunk.setdefault("metadata", {})
        text = chunk.get("text", "")
        chunk_id = meta.get("chunk_id", f"chunk_{idx:06d}")

        raw_cnt = raw_token_count(text)
        headroom_cnt = count_tokens(text, apply_headroom=True, headroom_ratio=headroom_ratio)

        meta["token_count"] = raw_cnt
        meta["token_headroom_count"] = headroom_cnt

        token_sizes.append(raw_cnt)

        if raw_cnt > max_token_limit:
            meta["exceeds_token_limit"] = True
            violating_ids.append(chunk_id)
        else:
            meta["exceeds_token_limit"] = False

    sorted_sizes = sorted(token_sizes)
    n = len(sorted_sizes)

    def percentile(p: float) -> int:
        k = (n - 1) * p
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return sorted_sizes[int(k)]
        return int(sorted_sizes[f] * (c - k) + sorted_sizes[c] * (k - f))

    return {
        "chunk_count": n,
        "min_tokens": sorted_sizes[0],
        "max_tokens": sorted_sizes[-1],
        "mean_tokens": round(sum(sorted_sizes) / n, 2),
        "p50_tokens": percentile(0.50),
        "p95_tokens": percentile(0.95),
        "p99_tokens": percentile(0.99),
        "violations_count": len(violating_ids),
        "violating_chunk_ids": violating_ids,
    }
