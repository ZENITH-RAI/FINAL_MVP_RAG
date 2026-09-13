"""
Context Token Budgeting and Structured Citation Context Assembler.

Guarantees zero-latency token accounting, anti-hallucination confidence cutoff,
greedy token budget packing, and citation-preserving markdown assembly.
"""

from typing import Any, Dict, List, Optional, Tuple

try:
    from .schemas import ContextAssemblyBundle, RerankedChunk
except (ImportError, ValueError):
    try:
        from schemas import ContextAssemblyBundle, RerankedChunk
    except (ImportError, AttributeError):
        import importlib.util
        from pathlib import Path
        _sch_path = Path(__file__).resolve().parent / "schemas.py"
        _spec = importlib.util.spec_from_file_location("_p9_schemas", str(_sch_path))
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        ContextAssemblyBundle = _mod.ContextAssemblyBundle
        RerankedChunk = _mod.RerankedChunk


def _extract_chunk_token_count(candidate: Any) -> int:
    """
    Extracts pre-computed token count directly from metadata (Phase 3).
    Zero runtime tokenization overhead.
    """
    meta = getattr(candidate, "metadata", {}) or {}
    token_cnt = meta.get("token_count")
    if token_cnt is not None:
        try:
            return int(token_cnt)
        except (ValueError, TypeError):
            pass

    # Safe fallback if metadata is absent
    text = getattr(candidate, "text", "")
    return max(1, int(len(text) / 3.8))


import logging

logger = logging.getLogger(__name__)


class ContextAssembler:
    """
    Packs scored candidate chunks into a strictly bounded token budget,
    dynamically expands chunk windows with adjacent parent context,
    and formats them with unambiguous source and page attribution anchors.
    """

    def _fetch_neighbor_texts(
        self,
        needed_pairs: List[Tuple[str, str]],
        candidate_map: Dict[Tuple[str, str], str],
    ) -> Dict[Tuple[str, str], str]:
        """
        Fetches text for (doc_id, chunk_id) pairs, using in-memory candidate map first,
        falling back to PostgreSQL if not in memory.
        """
        results: Dict[Tuple[str, str], str] = {}
        missing = []
        for pair in needed_pairs:
            if pair in candidate_map:
                results[pair] = candidate_map[pair]
            else:
                missing.append(pair)

        if missing:
            try:
                import os
                import psycopg2
                conn = psycopg2.connect(
                    host=os.getenv("POSTGRES_HOST", "localhost"),
                    port=int(os.getenv("POSTGRES_PORT", 5432)),
                    user=os.getenv("POSTGRES_USER", "postgres"),
                    password=os.getenv("POSTGRES_PASSWORD", "zenith123"),
                    dbname=os.getenv("POSTGRES_DB", "Ragstore"),
                    connect_timeout=2,
                )
                with conn.cursor() as cur:
                    for doc_id, chunk_id in missing:
                        cur.execute(
                            "SELECT text FROM document_chunks WHERE doc_id = %s AND chunk_id = %s LIMIT 1;",
                            (doc_id, chunk_id),
                        )
                        row = cur.fetchone()
                        if row and row[0]:
                            results[(doc_id, chunk_id)] = row[0]
                conn.close()
            except Exception as ex:
                logger.debug(f"[WINDOW_EXPANDER] Neighbor fetch from PostgreSQL skipped/failed: {ex}")

        return results

    def assemble(
        self,
        scored_candidates: List[Tuple[Any, float, int]],
        max_context_tokens: int = 2500,
        top_n: int = 5,
        score_threshold: float = 0.0001,
        latency_ms: float = 0.0,
        expand_window: bool = True,
    ) -> ContextAssemblyBundle:
        """
        Assembles winning chunks into a bounded token budget with confidence gating
        and dynamic Small-to-Big window expansion.

        Args:
            scored_candidates: List of (candidate, rerank_score, original_rrf_rank).
            max_context_tokens: Strict ceiling on context token budget.
            top_n: Maximum number of chunks to admit.
            score_threshold: Minimum relevance score cutoff (anti-hallucination guard, default: 0.0001).
            latency_ms: Total reranker and assembly latency.
            expand_window: If True, expand winning chunks with adjacent context while budget permits.

        Returns:
            ContextAssemblyBundle with formatted context and token accounting.
        """
        if not scored_candidates:
            return ContextAssemblyBundle(
                reranked_chunks=[],
                assembled_context="",
                total_tokens_used=0,
                tokens_remaining=max_context_tokens,
                has_sufficient_context=False,
                expanded_chunks_count=0,
                rerank_latency_ms=round(latency_ms, 2),
            )

        # 1. Filter candidates by score threshold
        filtered_candidates = [
            (cand, score, orig_rank)
            for (cand, score, orig_rank) in scored_candidates
            if score >= score_threshold
        ]

        # 1b. Resilient fallback for structural queries & high-confidence dual-channel hits
        if not filtered_candidates and scored_candidates:
            fallback_candidates = []
            for cand, score, orig_rank in scored_candidates:
                dense_score = getattr(cand, "dense_score", 0.0) or 0.0
                sparse_score = getattr(cand, "sparse_score", None)
                # Admitted if dual-channel agreement (both dense and sparse found it) and dense >= 0.60
                if sparse_score is not None and dense_score >= 0.60 and score >= 1e-4:
                    fallback_candidates.append((cand, score, orig_rank))

            if fallback_candidates:
                filtered_candidates = fallback_candidates

        if not filtered_candidates:
            return ContextAssemblyBundle(
                reranked_chunks=[],
                assembled_context="",
                total_tokens_used=0,
                tokens_remaining=max_context_tokens,
                has_sufficient_context=False,
                expanded_chunks_count=0,
                rerank_latency_ms=round(latency_ms, 2),
            )

        # 2. Greedy Budget Packing Algorithm (Pinpoint Focus Chunks)
        admitted_chunks: List[RerankedChunk] = []
        tokens_used = 0

        for cand, score, orig_rank in filtered_candidates:
            if len(admitted_chunks) >= top_n:
                break

            chunk_tokens = _extract_chunk_token_count(cand)

            # Check if chunk fits into remaining budget
            if tokens_used + chunk_tokens <= max_context_tokens:
                chunk_model = RerankedChunk(
                    chunk_id=getattr(cand, "chunk_id", "unknown"),
                    doc_id=getattr(cand, "doc_id", "unknown"),
                    page=getattr(cand, "page", None),
                    section=getattr(cand, "section", None),
                    text=getattr(cand, "text", ""),
                    rerank_score=score,
                    original_rrf_rank=orig_rank,
                    token_count=chunk_tokens,
                    is_expanded=False,
                )
                admitted_chunks.append(chunk_model)
                tokens_used += chunk_tokens

        # 2b. "Small-to-Big" Window Expansion (Hierarchical Context Stitching)
        expanded_count = 0
        if expand_window and admitted_chunks:
            # Build fast in-memory candidate map from retrieved pool
            candidate_map: Dict[Tuple[str, str], str] = {
                (getattr(c, "doc_id", ""), getattr(c, "chunk_id", "")): getattr(c, "text", "")
                for (c, _, _) in scored_candidates
                if hasattr(c, "chunk_id")
            }

            cand_lookup = {
                (getattr(c, "doc_id", ""), getattr(c, "chunk_id", "")): c
                for (c, _, _) in filtered_candidates
            }

            admitted_keys = {(chk.doc_id, chk.chunk_id) for chk in admitted_chunks}

            # Gather needed neighbor IDs
            needed_pairs: List[Tuple[str, str]] = []
            for chk in admitted_chunks:
                cand_obj = cand_lookup.get((chk.doc_id, chk.chunk_id))
                if not cand_obj:
                    continue
                meta = getattr(cand_obj, "metadata", {}) or {}
                prev_id = meta.get("prev_chunk_id")
                next_id = meta.get("next_chunk_id")
                if prev_id and (chk.doc_id, prev_id) not in admitted_keys:
                    needed_pairs.append((chk.doc_id, prev_id))
                if next_id and (chk.doc_id, next_id) not in admitted_keys:
                    needed_pairs.append((chk.doc_id, next_id))

            neighbor_texts = self._fetch_neighbor_texts(needed_pairs, candidate_map)

            # Expand admitted chunks in rank priority order as budget permits
            for chk in admitted_chunks:
                cand_obj = cand_lookup.get((chk.doc_id, chk.chunk_id))
                if not cand_obj:
                    continue
                meta = getattr(cand_obj, "metadata", {}) or {}
                prev_id = meta.get("prev_chunk_id")
                next_id = meta.get("next_chunk_id")

                prev_text = neighbor_texts.get((chk.doc_id, prev_id)) if prev_id and (chk.doc_id, prev_id) not in admitted_keys else None
                next_text = neighbor_texts.get((chk.doc_id, next_id)) if next_id and (chk.doc_id, next_id) not in admitted_keys else None

                if not prev_text and not next_text:
                    continue

                # Build expanded composite text
                curr_text = chk.text
                expanded_parts = []
                if prev_text:
                    expanded_parts.append(prev_text.strip())
                expanded_parts.append(curr_text.strip())
                if next_text:
                    expanded_parts.append(next_text.strip())

                stitched_text = "\n\n".join(expanded_parts)
                stitched_tokens = max(1, int(len(stitched_text) / 3.8))
                token_delta = stitched_tokens - chk.token_count

                # Verify expanded chunk fits within strict token budget ceiling
                if tokens_used + token_delta <= max_context_tokens:
                    chk.text = stitched_text
                    chk.token_count = stitched_tokens
                    tokens_used += token_delta
                    chk.is_expanded = True
                    expanded_count += 1

        # 3. Format Structured Markdown Context Block
        formatted_blocks = []
        for chk in admitted_chunks:
            page_str = str(chk.page) if chk.page is not None else "N/A"
            section_str = chk.section if chk.section else "N/A"

            header = f"[SOURCE: {chk.doc_id} | PAGE: {page_str} | SECTION: {section_str}]"
            block = f"{header}\n{chk.text.strip()}\n--------------------------------------------------"
            formatted_blocks.append(block)

        assembled_context = "\n\n".join(formatted_blocks)
        tokens_remaining = max(0, max_context_tokens - tokens_used)

        return ContextAssemblyBundle(
            reranked_chunks=admitted_chunks,
            assembled_context=assembled_context,
            total_tokens_used=tokens_used,
            tokens_remaining=tokens_remaining,
            has_sufficient_context=len(admitted_chunks) > 0,
            expanded_chunks_count=expanded_count,
            rerank_latency_ms=round(latency_ms, 2),
        )
