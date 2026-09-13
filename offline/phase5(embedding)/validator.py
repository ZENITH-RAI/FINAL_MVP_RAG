"""
Input and Vector Validation Utilities for Day 4 Embedding Module.
"""

import math
from typing import Any, Dict, List, Optional


def validate_chunk_item(item: Any, index: int) -> None:
    """
    Validates that a single input item matches the expected enriched chunk schema:
    {
        "text": str,
        "metadata": dict
    }
    """
    if not isinstance(item, dict):
        raise TypeError(
            f"Chunk at index {index} must be a dictionary, got {type(item).__name__}."
        )

    if "text" not in item:
        raise KeyError(f"Chunk at index {index} is missing required 'text' key.")

    if not isinstance(item["text"], str):
        raise TypeError(
            f"Chunk at index {index} 'text' field must be a string, got {type(item['text']).__name__}."
        )

    if not item["text"].strip():
        chunk_id = item.get("metadata", {}).get("chunk_id", f"index_{index}")
        raise ValueError(
            f"Chunk '{chunk_id}' at index {index} contains empty or whitespace-only text. "
            f"Meaningless empty text cannot be embedded, and fabricating dummy vectors is forbidden."
        )

    if "metadata" not in item:
        raise KeyError(f"Chunk at index {index} is missing required 'metadata' key.")

    if not isinstance(item["metadata"], dict):
        raise TypeError(
            f"Chunk at index {index} 'metadata' field must be a dict, got {type(item['metadata']).__name__}."
        )


def validate_chunks_input(chunks: List[Dict[str, Any]]) -> None:
    """Validates an entire list of input chunks."""
    if not isinstance(chunks, list):
        raise TypeError(f"Expected chunks to be a list, got {type(chunks).__name__}.")

    for idx, item in enumerate(chunks):
        validate_chunk_item(item, idx)


def validate_vector(
    vector: Any,
    expected_dim: Optional[int] = None,
    item_index: Optional[int] = None,
) -> None:
    """
    Strictly validates that a returned embedding vector is valid and ready for downstream storage:
    - Must be a non-empty list of numeric values (float/int).
    - Must not contain None, NaN, Infinity, or -Infinity.
    - If expected_dim is specified, length must match expected_dim exactly.
    """
    ctx = f" at index {item_index}" if item_index is not None else ""

    if vector is None:
        raise ValueError(f"Embedding vector{ctx} is None.")

    if not isinstance(vector, (list, tuple)):
        raise TypeError(f"Embedding vector{ctx} must be a list/tuple, got {type(vector).__name__}.")

    if len(vector) == 0:
        raise ValueError(f"Embedding vector{ctx} is empty (length 0).")

    if expected_dim is not None and len(vector) != expected_dim:
        raise ValueError(
            f"Embedding vector{ctx} dimensionality mismatch: "
            f"expected {expected_dim}, got {len(vector)}."
        )

    for i, val in enumerate(vector):
        if val is None:
            raise ValueError(f"Embedding vector{ctx} contains None at component {i}.")
        if not isinstance(val, (int, float)):
            raise TypeError(f"Embedding vector{ctx} contains non-numeric type {type(val).__name__} at component {i}.")
        if math.isnan(val):
            raise ValueError(f"Embedding vector{ctx} contains NaN at component {i}.")
        if math.isinf(val):
            raise ValueError(f"Embedding vector{ctx} contains Infinity at component {i}.")


def l2_normalize(vector: List[float]) -> List[float]:
    """Applies L2 normalization to a vector so that its Euclidean norm equals 1.0."""
    squared_sum = sum(x * x for x in vector)
    norm = math.sqrt(squared_sum)
    if norm < 1e-12:
        return vector
    return [x / norm for x in vector]
