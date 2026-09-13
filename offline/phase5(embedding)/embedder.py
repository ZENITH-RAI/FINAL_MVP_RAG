"""
Core Embedding Module for Day 4 RAG System.

Provides the primary public function `embed_chunks` to convert enriched chunks into
numerical vectors using Google Gemini embedding models, as well as `embed_texts` and `embed_query`
for batch processing and future retrieval compatibility.
"""

import copy
import random
import re
import time
from typing import Any, Dict, List, Optional

from google.genai import types
from google.genai.errors import APIError

try:
    from .client import get_gemini_client
    from .config import EmbeddingConfig
    from .validator import l2_normalize, validate_chunks_input, validate_vector
except (ImportError, ValueError):
    import importlib.util
    from pathlib import Path
    _pkg_dir = Path(__file__).resolve().parent
    def _imp(name):
        s = importlib.util.spec_from_file_location(f"_p5_{name}", str(_pkg_dir / f"{name}.py"))
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
        return m
    _cli = _imp("client")
    _cfg = _imp("config")
    _val = _imp("validator")
    get_gemini_client = _cli.get_gemini_client
    EmbeddingConfig = _cfg.EmbeddingConfig
    l2_normalize = _val.l2_normalize
    validate_chunks_input = _val.validate_chunks_input
    validate_vector = _val.validate_vector


def _embed_batch_with_retry(
    texts: List[str],
    config: EmbeddingConfig,
    client: Any,
) -> List[List[float]]:
    """
    Embeds a single batch of texts with bounded exponential backoff on transient errors.

    Raises:
        RuntimeError: If all retries are exhausted or non-transient API error occurs.
        ValueError: If returned embedding count or dimensions mismatch.
    """
    embed_config = types.EmbedContentConfig(
        task_type=config.task_type,
        output_dimensionality=config.output_dimensionality,
    )

    backoff = config.initial_backoff

    for attempt in range(1, config.max_retries + 1):
        try:
            response = client.models.embed_content(
                model=config.model_name,
                contents=texts,
                config=embed_config,
            )

            embeddings_raw = response.embeddings
            if not embeddings_raw or len(embeddings_raw) != len(texts):
                raise ValueError(
                    f"Gemini API returned {len(embeddings_raw) if embeddings_raw else 0} embeddings "
                    f"for a batch of {len(texts)} texts."
                )

            batch_vectors: List[List[float]] = []
            for i, emb in enumerate(embeddings_raw):
                vec = list(emb.values)
                validate_vector(vec, expected_dim=config.output_dimensionality, item_index=i)
                if config.normalize:
                    vec = l2_normalize(vec)
                batch_vectors.append(vec)

            return batch_vectors

        except APIError as e:
            # Check for rate limit (429) or transient server errors (500, 503)
            is_rate_limit = getattr(e, "code", None) == 429 or "RESOURCE_EXHAUSTED" in str(e)
            is_transient = is_rate_limit or getattr(e, "code", None) in (500, 502, 503, 504)

            if is_transient and attempt < config.max_retries:
                err_str = str(e)
                suggested_delay = 0.0
                delay_match = re.search(r'(?:retry in|retryDelay[\'":\s]+)(\d+(?:\.\d+)?)', err_str, re.IGNORECASE)
                if delay_match:
                    try:
                        suggested_delay = float(delay_match.group(1)) + 2.0
                    except ValueError:
                        pass

                # Add jitter to avoid thundering herd problem
                jitter = random.uniform(0.9, 1.2)
                calc_backoff = min(backoff * jitter, config.max_backoff)
                sleep_duration = max(calc_backoff, suggested_delay)

                print(
                    f"[WARN] Gemini API transient error (attempt {attempt}/{config.max_retries}): {e}. "
                    f"Retrying in {sleep_duration:.2f}s..."
                )
                time.sleep(sleep_duration)
                backoff = max(backoff * 2.0, 5.0)
            else:
                raise RuntimeError(
                    f"Gemini API failed permanently after {attempt} attempts: {e}"
                ) from e

        except Exception as e:
            # For non-API errors (network failure, connection reset)
            if attempt < config.max_retries:
                jitter = random.uniform(0.5, 1.5)
                sleep_duration = min(backoff * jitter, config.max_backoff)
                print(
                    f"[WARN] Network/request error (attempt {attempt}/{config.max_retries}): {e}. "
                    f"Retrying in {sleep_duration:.2f}s..."
                )
                time.sleep(sleep_duration)
                backoff *= 2.0
            else:
                raise RuntimeError(
                    f"Failed to embed batch after {attempt} attempts: {e}"
                ) from e

    raise RuntimeError("Exhausted all retries without obtaining embeddings.")


def embed_texts(
    texts: List[str],
    config: Optional[EmbeddingConfig] = None,
) -> List[List[float]]:
    """
    Embeds an arbitrary list of text strings in batches using Gemini embedding models.

    Args:
        texts: List of text strings to embed.
        config: Optional EmbeddingConfig.

    Returns:
        List of numerical embedding vectors in exact 1:1 input order.
    """
    if not texts:
        return []

    cfg = config or EmbeddingConfig()
    client = get_gemini_client(api_key=cfg.api_key)

    all_vectors: List[List[float]] = []
    total = len(texts)
    batch_size = max(1, cfg.batch_size)

    for start_idx in range(0, total, batch_size):
        batch = texts[start_idx : start_idx + batch_size]
        batch_vectors = _embed_batch_with_retry(batch, cfg, client)
        all_vectors.extend(batch_vectors)

        # Proactive inter-batch delay to stay under Free Tier RPM ceiling
        if cfg.rate_limit_delay > 0 and (start_idx + batch_size) < total:
            time.sleep(cfg.rate_limit_delay)

    if len(all_vectors) != total:
        raise ValueError(
            f"Embedding count mismatch: expected {total} vectors, got {len(all_vectors)}."
        )

    return all_vectors


def embed_chunks(
    chunks: List[Dict[str, Any]],
    config: Optional[EmbeddingConfig] = None,
) -> List[Dict[str, Any]]:
    """
    Primary Public Function for Day 4.

    Accepts enriched chunks produced by Day 3, embeds the content of each chunk's
    'text' field using Google Gemini, and returns the enriched chunks with their
    numerical embedding vectors attached.

    Integrity Guarantees:
    - len(output) == len(input)
    - Input order is strictly preserved.
    - Original 'text' and 'metadata' remain 100% unaltered.
    - No metadata fields are embedded into the semantic vector.
    - Every embedding is strictly validated (finite, non-empty, correct dimensionality).

    Input:
        [
            {
                "text": "...",
                "metadata": { "chunk_id": "...", "chunk_index": 0, ... }
            }
        ]

    Output:
        [
            {
                "text": "...",
                "metadata": { "chunk_id": "...", "chunk_index": 0, ... },
                "embedding": [0.0123, -0.0456, ...]
            }
        ]
    """
    # 1. Strict schema validation
    validate_chunks_input(chunks)

    if not chunks:
        return []

    cfg = config or EmbeddingConfig()

    # 2. Extract only chunk text for embedding (no internal metadata concatenated)
    texts_to_embed = [chunk["text"] for chunk in chunks]

    # 3. Generate embeddings in batches with automatic retries and rate limit management
    vectors = embed_texts(texts_to_embed, config=cfg)

    # 4. Construct output dictionaries preserving exact input ordering and contents
    output_chunks: List[Dict[str, Any]] = []
    for i, chunk in enumerate(chunks):
        embedded_item = {
            "text": chunk["text"],
            "metadata": copy.deepcopy(chunk["metadata"]),
            "embedding": vectors[i],
        }
        output_chunks.append(embedded_item)

    return output_chunks


def embed_query(
    query: str,
    config: Optional[EmbeddingConfig] = None,
) -> List[float]:
    """
    Query embedding helper ensuring full future compatibility for retrieval pipelines:
    User Query -> Query Embedding -> Vector Retrieval.

    Uses task_type="RETRIEVAL_QUERY" to align with Gemini's dual-encoder architecture.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    cfg = copy.copy(config or EmbeddingConfig())
    cfg.task_type = "RETRIEVAL_QUERY"

    vectors = embed_texts([query], config=cfg)
    return vectors[0]
