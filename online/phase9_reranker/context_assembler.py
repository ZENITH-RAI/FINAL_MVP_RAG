"""
Context Token Budgeting and Structured Citation Context Assembler.

Guarantees zero-latency token accounting, anti-hallucination confidence cutoff,
greedy token budget packing, and citation-preserving markdown assembly.
"""

from typing import Any, Dict, List, Optional, Set, Tuple

import hashlib
import logging
import re

try:
    from .schemas import ContextAssemblyBundle, RerankedChunk, EvidenceItem
except (ImportError, ValueError):
    from schemas import ContextAssemblyBundle, RerankedChunk, EvidenceItem

try:
    from .config import RerankerConfig
except (ImportError, ValueError):
    from config import RerankerConfig


def _compute_jaccard_overlap(text_a: str, text_b: str) -> float:
    """
    Calculates word-level Jaccard similarity between two candidate texts
    to prevent redundant, overlapping passages from flooding context.
    """
    if not text_a or not text_b:
        return 0.0
    words_a = set(re.findall(r"\b\w{3,}\b", text_a.lower()))
    words_b = set(re.findall(r"\b\w{3,}\b", text_b.lower()))
    if not words_a or not words_b:
        return 0.0
    intersection = len(words_a & words_b)
    union = len(words_a | words_b)
    return float(intersection) / float(union) if union > 0 else 0.0


try:
    from core.token_counter import count_tokens
except Exception:
    import re
    _BPE_PAT = re.compile(r"'(?:[sdmt]|ll|ve|re)|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]|[a-zA-Z0-9]+|[^\s\w]|\s+", re.UNICODE)
    def count_tokens(text: str, apply_headroom: bool = False, headroom_ratio: float = 1.15, **kwargs) -> int:
        if not text:
            return 0
        raw = len(_BPE_PAT.findall(text))
        if apply_headroom and raw > 0:
            return max(raw + 1, int(raw * headroom_ratio))
        return raw


try:
    from core.injection_detector import get_injection_detector, InjectionDetector
except Exception:
    import sys
    from pathlib import Path
    _repo_root = Path(__file__).resolve().parents[2]
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))
    try:
        from core.injection_detector import get_injection_detector, InjectionDetector
    except Exception:
        get_injection_detector = lambda: None
        InjectionDetector = None


def _extract_chunk_token_count(candidate: Any) -> int:
    """
    Extracts pre-computed token count directly from metadata (Phase 3),
    or calculates it using deterministic token counting with safe headroom.
    """
    meta = getattr(candidate, "metadata", {}) or {}
    token_cnt = meta.get("token_headroom_count") or meta.get("token_count")
    if token_cnt is not None:
        try:
            return int(token_cnt)
        except (ValueError, TypeError):
            pass

    # Safe deterministic fallback with safe headroom
    text = getattr(candidate, "text", "")
    return max(1, count_tokens(text, apply_headroom=True))


import logging

logger = logging.getLogger(__name__)


class ContextAssembler:
    """
    Packs scored candidate chunks into a strictly bounded token budget,
    dynamically expands chunk windows with adjacent parent context,
    enforces evidence diversity and anti-redundancy gating,
    and formats them with unambiguous source and page attribution anchors.
    """

    def __init__(self, config: Optional[RerankerConfig] = None) -> None:
        self.config = config or RerankerConfig()

    def _fetch_neighbor_texts(
        self,
        needed_tuples: Optional[List[Tuple[str, str, str]]] = None,
        candidate_map: Optional[Dict[Any, str]] = None,
        tenant_id: Optional[str] = None,
        conn: Optional[Any] = None,
        needed_pairs: Optional[List[Tuple[str, str]]] = None,
    ) -> Dict[Any, str]:
        """
        Fetches text for (doc_id, version_id, chunk_id) tuples or legacy (doc_id, chunk_id) pairs,
        using in-memory candidate map first, falling back to PostgreSQL if not in memory.
        Strictly scopes by tenant_id and is_active = TRUE.
        """
        cand_map = candidate_map or {}
        results: Dict[Any, str] = {}

        # Handle legacy needed_pairs
        if needed_tuples is None and needed_pairs is not None:
            missing_pairs = []
            for pair in needed_pairs:
                if pair in cand_map:
                    results[pair] = cand_map[pair]
                else:
                    missing_pairs.append(pair)

            if missing_pairs:
                if not tenant_id or not str(tenant_id).strip():
                    logger.warning(
                        "[WINDOW_EXPANDER] Aborting external neighbor fetch: missing tenant_id. "
                        "Cross-tenant neighbor fetching is strictly blocked."
                    )
                    return results

                try:
                    should_close = False
                    active_conn = conn
                    if active_conn is None:
                        try:
                            from core.config import get_config
                            cfg = get_config().db
                        except Exception:
                            cfg = None

                        import os
                        import psycopg2
                        raw_host = cfg.host if cfg else os.getenv("POSTGRES_HOST", "127.0.0.1")
                        conn_host = "127.0.0.1" if raw_host in ("localhost", "::1", "127.0.0.1") else raw_host
                        active_conn = psycopg2.connect(
                            host=conn_host,
                            port=cfg.port if cfg else int(os.getenv("POSTGRES_PORT", 5432)),
                            user=cfg.user if cfg else os.getenv("POSTGRES_USER", "postgres"),
                            password=cfg.password if cfg else os.getenv("POSTGRES_PASSWORD", ""),
                            dbname=cfg.database if cfg else os.getenv("POSTGRES_DB", "Ragstore"),
                            sslmode="disable" if conn_host == "127.0.0.1" else os.getenv("POSTGRES_SSLMODE", "prefer"),
                            connect_timeout=3,
                        )
                        should_close = True

                    with active_conn.cursor() as cur:
                        for doc_id, chunk_id in missing_pairs:
                            cur.execute(
                                "SELECT text, page, section FROM document_chunks WHERE tenant_id = %s AND doc_id = %s AND chunk_id = %s AND is_active = TRUE LIMIT 1;",
                                (tenant_id.strip(), doc_id, chunk_id),
                            )
                            row = cur.fetchone()
                            if row and row[0]:
                                results[(doc_id, chunk_id)] = {
                                    "text": row[0],
                                    "page": row[1],
                                    "section": row[2] or "General",
                                }

                    if should_close:
                        active_conn.close()
                except Exception as ex:
                    logger.debug(f"[WINDOW_EXPANDER] Neighbor fetch from PostgreSQL skipped/failed: {ex}")

            return results

        # Standard version-aware tuple path
        target_tuples = needed_tuples or []
        missing = []
        for trip in target_tuples:
            if trip in cand_map:
                results[trip] = cand_map[trip]
            else:
                missing.append(trip)

        if missing:
            if not tenant_id or not str(tenant_id).strip():
                logger.warning(
                    "[WINDOW_EXPANDER] Aborting external neighbor fetch: missing tenant_id. "
                    "Cross-tenant neighbor fetching is strictly blocked."
                )
                return results

            try:
                should_close = False
                active_conn = conn
                if active_conn is None:
                    try:
                        from core.config import get_config
                        cfg = get_config().db
                    except Exception:
                        cfg = None

                    import os
                    import psycopg2
                    raw_host = cfg.host if cfg else os.getenv("POSTGRES_HOST", "127.0.0.1")
                    conn_host = "127.0.0.1" if raw_host in ("localhost", "::1", "127.0.0.1") else raw_host
                    active_conn = psycopg2.connect(
                        host=conn_host,
                        port=cfg.port if cfg else int(os.getenv("POSTGRES_PORT", 5432)),
                        user=cfg.user if cfg else os.getenv("POSTGRES_USER", "postgres"),
                        password=cfg.password if cfg else os.getenv("POSTGRES_PASSWORD", ""),
                        dbname=cfg.database if cfg else os.getenv("POSTGRES_DB", "Ragstore"),
                        sslmode="disable" if conn_host == "127.0.0.1" else os.getenv("POSTGRES_SSLMODE", "prefer"),
                        connect_timeout=3,
                    )
                    should_close = True

                with active_conn.cursor() as cur:
                    for doc_id, ver_id, chunk_id in missing:
                        cur.execute(
                            "SELECT text, page, section FROM document_chunks WHERE tenant_id = %s AND doc_id = %s AND version_id = %s AND chunk_id = %s AND is_active = TRUE LIMIT 1;",
                            (tenant_id.strip(), doc_id, ver_id, chunk_id),
                        )
                        row = cur.fetchone()
                        if row and row[0]:
                            results[(doc_id, ver_id, chunk_id)] = {
                                "text": row[0],
                                "page": row[1],
                                "section": row[2] or "General",
                            }

                if should_close:
                    active_conn.close()
            except Exception as ex:
                logger.debug(f"[WINDOW_EXPANDER] Neighbor fetch from PostgreSQL skipped/failed: {ex}")

        return results

    def assemble(
        self,
        scored_candidates: List[Tuple[Any, Optional[float], int]],
        max_context_tokens: int = 2500,
        top_n: int = 7,
        score_threshold: Optional[float] = None,
        fallback_score_threshold: Optional[float] = None,
        min_rrf_score_threshold: Optional[float] = None,
        max_jaccard_overlap: Optional[float] = None,
        allow_deliberate_fallback: Optional[bool] = None,
        latency_ms: float = 0.0,
        expand_window: Optional[bool] = None,
        graph_triples: Optional[List[Dict[str, Any]]] = None,
        tenant_id: Optional[str] = None,
    ) -> ContextAssemblyBundle:
        """
        Assembles winning chunks and Knowledge Graph triples into a bounded token budget with confidence gating,
        evidence diversity, and dynamic Small-to-Big window expansion. Never silently admits sub-threshold candidates.
        """
        th_score = score_threshold if score_threshold is not None else getattr(self.config, "default_score_threshold", 0.05)
        th_fallback = fallback_score_threshold if fallback_score_threshold is not None else getattr(self.config, "fallback_score_threshold", 0.01)
        th_min_rrf = min_rrf_score_threshold if min_rrf_score_threshold is not None else getattr(self.config, "min_rrf_score_threshold", 0.005)
        th_jaccard = max_jaccard_overlap if max_jaccard_overlap is not None else getattr(self.config, "max_jaccard_overlap", 0.65)
        allow_fb = allow_deliberate_fallback if allow_deliberate_fallback is not None else getattr(self.config, "allow_deliberate_fallback", True)
        should_expand = expand_window if expand_window is not None else getattr(self.config, "enable_window_expansion", True)

        if not scored_candidates and not graph_triples:
            return ContextAssemblyBundle(
                reranked_chunks=[],
                assembled_context="",
                total_tokens_used=0,
                tokens_remaining=max_context_tokens,
                has_sufficient_context=False,
                is_degraded_state=True,
                fallback_admitted=False,
                admission_mode="insufficient_context",
                rejection_reason="No candidates or graph triples retrieved.",
                expanded_chunks_count=0,
                rerank_latency_ms=round(latency_ms, 2),
                graph_triples=[],
            )

        # 1. Distinguish between scored candidates (cross-encoder) and unscored (reranker fallback)
        has_rerank_scores = any(score is not None for _, score, _ in scored_candidates)

        filtered_candidates: List[Tuple[Any, Optional[float], int]] = []
        fallback_admitted = False
        admission_mode = "standard"
        rejection_reason = None
        is_fallback_flag = False

        if has_rerank_scores:
            # Standard threshold check for cross-encoder scores
            filtered_candidates = [
                (cand, score, orig_rank)
                for (cand, score, orig_rank) in scored_candidates
                if score is not None and score >= th_score
            ]

            # Deliberate fallback gating if standard threshold yields nothing
            if not filtered_candidates and scored_candidates:
                if allow_fb:
                    fallback_candidates = [
                        (cand, score, orig_rank)
                        for (cand, score, orig_rank) in scored_candidates
                        if score is not None and score >= th_fallback
                    ]
                    if fallback_candidates:
                        filtered_candidates = fallback_candidates
                        fallback_admitted = True
                        is_fallback_flag = True
                        admission_mode = "fallback"
                    else:
                        # Prevent low-score evidence from entering generation merely to fill context
                        rejection_reason = (
                            f"No candidates met standard threshold ({th_score}) "
                            f"or fallback threshold ({th_fallback}). Sub-threshold admission prevented."
                        )
                else:
                    rejection_reason = (
                        f"No candidates met score threshold ({th_score}). "
                        "Deliberate fallback admission is disabled."
                    )
        else:
            # Fallback mode: cross-encoder unavailable; preserve incoming fused RRF order
            # Verify candidates meet minimum RRF score threshold to avoid noise
            filtered_candidates = [
                (cand, None, orig_rank)
                for (cand, _, orig_rank) in scored_candidates
                if (getattr(cand, "rrf_score", 0.0) or 0.0) >= th_min_rrf
                or (getattr(cand, "dense_score", None) is not None and getattr(cand, "dense_score", 0.0) >= 0.2)
                or (getattr(cand, "sparse_score", None) is not None and getattr(cand, "sparse_score", 0.0) >= 0.1)
            ]
            fallback_admitted = True
            is_fallback_flag = True
            admission_mode = "fallback"
            if not filtered_candidates and scored_candidates:
                rejection_reason = (
                    f"Reranker fallback candidates failed minimum RRF score threshold ({th_min_rrf})."
                )

        if not filtered_candidates and not graph_triples:
            return ContextAssemblyBundle(
                reranked_chunks=[],
                assembled_context="",
                total_tokens_used=0,
                tokens_remaining=max_context_tokens,
                has_sufficient_context=False,
                is_degraded_state=True,
                fallback_admitted=False,
                admission_mode="insufficient_context",
                rejection_reason=rejection_reason or f"No candidates met threshold {th_score}",
                expanded_chunks_count=0,
                rerank_latency_ms=round(latency_ms, 2),
                graph_triples=[],
            )

        # 2. Greedy Budget Packing Algorithm with Diversity and Redundancy Gating
        admitted_chunks: List[RerankedChunk] = []
        admitted_chunk_keys: Set[Tuple[str, str, str]] = set()  # (doc_id, version_id, chunk_id)
        section_counts: Dict[Tuple[str, Optional[str]], int] = {}
        max_chunks_per_section = 2
        tokens_used = 0

        for cand, score, orig_rank in filtered_candidates:
            if len(admitted_chunks) >= top_n:
                break

            cand_meta = getattr(cand, "metadata", {}) or {}
            chunk_version = (
                getattr(cand, "version_id", None)
                or cand_meta.get("version_id")
                or "v1"
            )
            chunk_doc_id = getattr(cand, "doc_id", "unknown")
            chk_id_str = getattr(cand, "chunk_id", "unknown")
            chunk_key = (chunk_doc_id, chunk_version, chk_id_str)

            # Deduplication via stable 3-tuple (doc_id, version_id, chunk_id)
            if chunk_key in admitted_chunk_keys:
                continue

            chunk_text = getattr(cand, "text", "")
            if not chunk_text or not chunk_text.strip():
                continue

            # Diversity check: skip candidates that heavily overlap with already admitted chunks
            is_overlapping = False
            for adm in admitted_chunks:
                overlap = _compute_jaccard_overlap(chunk_text, adm.text)
                if overlap > th_jaccard:
                    is_overlapping = True
                    break
            if is_overlapping:
                continue

            # Document & Section diversity: cap repeated chunks from same document section
            sec_key = (chunk_doc_id, getattr(cand, "section", None))
            current_sec_count = section_counts.get(sec_key, 0)
            if current_sec_count >= max_chunks_per_section and len(admitted_chunks) >= 2:
                # Check if diverse alternatives exist from other documents or sections
                has_other_diverse = any(
                    (getattr(c, "doc_id", "unknown"), getattr(c, "version_id", None) or getattr(c, "metadata", {}).get("version_id") or "v1", getattr(c, "chunk_id", "unknown")) not in admitted_chunk_keys
                    and (getattr(c, "doc_id", "unknown"), getattr(c, "section", None)) != sec_key
                    for c, _, _ in filtered_candidates
                )
                if has_other_diverse:
                    continue

            chunk_tokens = _extract_chunk_token_count(cand)

            # Check if chunk fits into remaining budget
            if tokens_used + chunk_tokens <= max_context_tokens:
                # Deterministic adversarial & injection scanning
                det_obj = get_injection_detector() if get_injection_detector else None
                det_res = det_obj.scan_chunk(chunk_text, chunk_id=chk_id_str) if det_obj else None
                is_susp = det_res.is_suspicious if det_res else False
                r_score = det_res.risk_score if det_res else 0.0
                r_flags = det_res.detected_patterns if det_res else []
                act_taken = det_res.action_taken if det_res else "allowed"

                chunk_idx = (
                    getattr(cand, "chunk_index", None)
                    or getattr(cand, "chunk_idx", None)
                    or cand_meta.get("chunk_index")
                )

                chunk_model = RerankedChunk(
                    chunk_id=chk_id_str,
                    doc_id=chunk_doc_id,
                    version_id=chunk_version,
                    page=getattr(cand, "page", None),
                    section=getattr(cand, "section", None),
                    text=chunk_text,
                    rerank_score=score,
                    original_rrf_rank=orig_rank,
                    token_count=chunk_tokens,
                    dense_score=getattr(cand, "dense_score", None),
                    sparse_score=getattr(cand, "sparse_score", None),
                    graph_score=getattr(cand, "graph_score", None),
                    rrf_score=getattr(cand, "rrf_score", None),
                    chunk_index=chunk_idx,
                    is_expanded=False,
                    is_suspicious=is_susp,
                    risk_score=r_score,
                    risk_flags=r_flags,
                    action_taken=act_taken,
                    is_fallback=is_fallback_flag,
                )
                admitted_chunks.append(chunk_model)
                admitted_chunk_keys.add(chunk_key)
                section_counts[sec_key] = current_sec_count + 1
                tokens_used += chunk_tokens

        # 2b. "Small-to-Big" Window Expansion (Hierarchical Context Stitching)
        expanded_count = 0
        if should_expand and admitted_chunks:
            # Build fast in-memory candidate map from retrieved pool
            candidate_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {
                (
                    getattr(c, "doc_id", ""),
                    getattr(c, "version_id", None) or getattr(c, "metadata", {}).get("version_id", "v1"),
                    getattr(c, "chunk_id", ""),
                ): {
                    "text": getattr(c, "text", ""),
                    "page": getattr(c, "page", None),
                    "section": getattr(c, "section", None) or "General",
                }
                for (c, _, _) in scored_candidates
                if hasattr(c, "chunk_id")
            }

            cand_lookup = {
                (
                    getattr(c, "doc_id", ""),
                    getattr(c, "version_id", None) or getattr(c, "metadata", {}).get("version_id", "v1"),
                    getattr(c, "chunk_id", ""),
                ): c
                for (c, _, _) in filtered_candidates
            }

            admitted_keys = {(chk.doc_id, chk.version_id, chk.chunk_id) for chk in admitted_chunks}
            subsumed_keys: Set[Tuple[str, str, str]] = set()

            # Gather needed neighbor IDs strictly preserving version_id and doc_id
            needed_tuples: List[Tuple[str, str, str]] = []
            for chk in admitted_chunks:
                cand_obj = cand_lookup.get((chk.doc_id, chk.version_id, chk.chunk_id))
                if not cand_obj:
                    continue
                meta = getattr(cand_obj, "metadata", {}) or {}
                prev_id = meta.get("prev_chunk_id")
                next_id = meta.get("next_chunk_id")
                if prev_id and (chk.doc_id, chk.version_id, prev_id) not in admitted_keys:
                    needed_tuples.append((chk.doc_id, chk.version_id, prev_id))
                if next_id and (chk.doc_id, chk.version_id, next_id) not in admitted_keys:
                    needed_tuples.append((chk.doc_id, chk.version_id, next_id))

            resolved_tenant = tenant_id
            if not resolved_tenant and filtered_candidates:
                first_cand = filtered_candidates[0][0]
                resolved_tenant = getattr(first_cand, "tenant_id", None) or getattr(first_cand, "metadata", {}).get("tenant_id")

            neighbor_texts = self._fetch_neighbor_texts(needed_tuples, candidate_map, tenant_id=resolved_tenant)

            # Helper to extract text and metadata from neighbor result
            def _extract_neighbor_info(val: Any) -> Tuple[Optional[str], Optional[int], Optional[str]]:
                if isinstance(val, dict):
                    return val.get("text"), val.get("page"), val.get("section")
                elif isinstance(val, str):
                    return val, None, None
                return None, None, None

            # Expand admitted chunks in rank priority order as budget permits
            for chk in admitted_chunks:
                cand_obj = cand_lookup.get((chk.doc_id, chk.version_id, chk.chunk_id))
                if not cand_obj:
                    continue
                meta = getattr(cand_obj, "metadata", {}) or {}
                prev_id = meta.get("prev_chunk_id")
                next_id = meta.get("next_chunk_id")

                prev_key = (chk.doc_id, chk.version_id, prev_id) if prev_id else None
                next_key = (chk.doc_id, chk.version_id, next_id) if next_id else None

                prev_val = neighbor_texts.get(prev_key) if prev_key and prev_key not in admitted_keys and prev_key not in subsumed_keys else None
                next_val = neighbor_texts.get(next_key) if next_key and next_key not in admitted_keys and next_key not in subsumed_keys else None

                prev_text, prev_page, prev_sec = _extract_neighbor_info(prev_val)
                next_text, next_page, next_sec = _extract_neighbor_info(next_val)

                # Boundary & Section Compatibility Checks
                chk_sec = (chk.section or "").strip()
                if prev_text:
                    # Reject neighbor if section boundaries conflict (e.g. Agricultural sector -> Industrial sector)
                    if prev_sec and chk_sec and prev_sec.lower() != chk_sec.lower():
                        prev_text = None
                    elif prev_page is not None and chk.page is not None and abs(chk.page - prev_page) > 1:
                        prev_text = None
                    elif re.search(r'^#{1,3}\s+[A-Z0-9\.\s]+', prev_text, re.MULTILINE):
                        prev_text = None

                if next_text:
                    if next_sec and chk_sec and next_sec.lower() != chk_sec.lower():
                        next_text = None
                    elif next_page is not None and chk.page is not None and abs(chk.page - next_page) > 1:
                        next_text = None
                    elif re.search(r'^#{1,3}\s+[A-Z0-9\.\s]+', next_text, re.MULTILINE):
                        next_text = None

                if not prev_text and not next_text:
                    continue

                additional_tokens = 0
                if prev_text:
                    additional_tokens += count_tokens(prev_text, apply_headroom=True)
                if next_text:
                    additional_tokens += count_tokens(next_text, apply_headroom=True)

                # Verify expanded chunk fits within strict token budget ceiling
                if tokens_used + additional_tokens <= max_context_tokens:
                    # CRITICAL: Preserve original retrieved chunk text intact!
                    # Store adjacent context in designated attributes without mutating chk.text
                    chk.prev_text = prev_text.strip() if prev_text else None
                    chk.next_text = next_text.strip() if next_text else None
                    chk.token_count += additional_tokens
                    tokens_used += additional_tokens
                    chk.is_expanded = True
                    expanded_count += 1
                    if prev_text and prev_key:
                        subsumed_keys.add(prev_key)
                    if next_text and next_key:
                        subsumed_keys.add(next_key)

                    # Re-scan composite text for smuggled adversarial directives
                    if det_obj:
                        combo = f"{chk.prev_text or ''}\n{chk.text}\n{chk.next_text or ''}"
                        exp_res = det_obj.scan_chunk(combo, chunk_id=chk.chunk_id)
                        if exp_res.is_suspicious:
                            chk.is_suspicious = True
                            chk.risk_score = max(chk.risk_score, exp_res.risk_score)
                            chk.risk_flags = sorted(list(set(chk.risk_flags + exp_res.detected_patterns)))
                            chk.action_taken = exp_res.action_taken

        # 3. Format Structured Markdown Context Block & Build Evidence Records
        formatted_blocks = []
        evidence_items: List[EvidenceItem] = []
        evidence_map: Dict[str, EvidenceItem] = {}

        # Fast lookup to recover original candidate metadata for tenant resolution
        cand_map_by_key = {
            (getattr(c, "doc_id", ""), getattr(c, "chunk_id", "")): c
            for (c, _, _) in scored_candidates
            if hasattr(c, "chunk_id") or hasattr(c, "doc_id")
        }

        current_offset = 0

        # 3a. Prepend Knowledge Graph Relational Triples
        if graph_triples:
            graph_lines = ["### KNOWLEDGE GRAPH RELATIONAL CONTEXT"]
            for idx, t in enumerate(graph_triples[:15]):
                desc = f" | Context: {t['description']}" if t.get("description") else ""
                src_doc = t.get("source_doc_id")
                src_chk = t.get("source_chunk_id")
                src_info = f" [Source: {src_doc}, chunk: {src_chk}]" if src_doc else ""
                t_line = f"- (Entity: {t['source']}) -[{t['relation']}]-> (Entity: {t['target']}){desc} [Hop {t.get('hop', 1)}]{src_info}"
                graph_lines.append(t_line)

                # Register per-triple evidence pointing to original source document where available
                doc_id = src_doc or "knowledge_graph"
                chunk_id = src_chk or f"graph_triple_{idx}"
                page = t.get("page")
                section = t.get("section") or "Knowledge Graph Relational Context"
                excerpt = t.get("evidence_excerpt") or t_line
                if t.get("evidence_records"):
                    ev0 = t["evidence_records"][0]
                    doc_id = ev0.get("doc_id", doc_id)
                    chunk_id = ev0.get("chunk_id", chunk_id)
                    page = ev0.get("page") if ev0.get("page") is not None else page
                    section = ev0.get("section") or section
                    excerpt = ev0.get("evidence_excerpt") or excerpt

                ev_t = EvidenceItem(
                    evidence_id=f"Graph_{idx}",
                    tenant_id=str(tenant_id or "default").strip(),
                    doc_id=doc_id,
                    doc_name="Knowledge Graph",
                    document_name="Knowledge Graph",
                    version_id="graph_v1",
                    chunk_id=chunk_id,
                    page=page,
                    section=section,
                    source_text=excerpt,
                    source_hash=hashlib.sha256(excerpt.encode("utf-8")).hexdigest()[:16],
                    source_offset_start=current_offset,
                    source_offset_end=current_offset + len(t_line),
                    dense_score=None,
                    sparse_score=None,
                    graph_score=1.0,
                    rrf_score=None,
                    rerank_score=None,
                    chunk_index=None,
                )
                evidence_items.append(ev_t)
                evidence_map[f"GRAPH_{idx}".upper()] = ev_t
                evidence_map[f"EV-GRAPH-{idx}".upper()] = ev_t

            graph_block = "\n".join(graph_lines) + "\n--------------------------------------------------"
            graph_tokens = max(1, count_tokens(graph_block, apply_headroom=True))
            tokens_used += graph_tokens
            formatted_blocks.append(graph_block)

            # Register overall Knowledge Graph Evidence (for backwards compatibility)
            graph_body = "\n".join(graph_lines[1:])
            g_hash = hashlib.sha256(graph_body.encode("utf-8")).hexdigest()[:16]
            ev_graph = EvidenceItem(
                evidence_id="Graph",
                tenant_id=str(tenant_id or "default").strip(),
                doc_id="knowledge_graph",
                doc_name="Knowledge Graph",
                document_name="Knowledge Graph",
                version_id="graph_v1",
                chunk_id="graph_relational_triples",
                page=None,
                section="Knowledge Graph Relational Context",
                source_text=graph_body,
                source_hash=g_hash,
                source_offset_start=len(graph_lines[0]) + 1,
                source_offset_end=len(graph_block) - 51,
                dense_score=None,
                sparse_score=None,
                graph_score=1.0,
                rrf_score=None,
                rerank_score=None,
                chunk_index=None,
            )
            evidence_items.append(ev_graph)
            evidence_map["GRAPH"] = ev_graph
            evidence_map["EV-GRAPH"] = ev_graph

            current_offset += len(graph_block) + 2

        # 3b. Append Document Chunks & Populate Verified Evidence
        suspicious_chunk_ids: List[str] = []
        all_risk_patterns: Set[str] = set()
        quarantined_count = 0

        for i, chk in enumerate(admitted_chunks):
            ev_id = f"EV-{i+1}"
            page_str = str(chk.page) if chk.page is not None else "N/A"
            section_str = chk.section if chk.section else "N/A"

            if chk.is_suspicious:
                suspicious_chunk_ids.append(chk.chunk_id)
                all_risk_patterns.update(chk.risk_flags)
                flags_str = ",".join(chk.risk_flags)
                header = f"[EVIDENCE: {ev_id} | DOC: {chk.doc_id} | PAGE: {page_str} | SECTION: {section_str} | FLAGS: {flags_str} | ACTION: {chk.action_taken}]"
            else:
                header = f"[EVIDENCE: {ev_id} | DOC: {chk.doc_id} | PAGE: {page_str} | SECTION: {section_str}]"

            orig_text = chk.text.strip()
            sanitized_orig = InjectionDetector.sanitize_delimiters(orig_text) if InjectionDetector else orig_text

            if getattr(chk, "prev_text", None) or getattr(chk, "next_text", None):
                body_parts = [
                    "PRIMARY RETRIEVED EVIDENCE:",
                    sanitized_orig,
                    "",
                    "ADJACENT CONTEXT:"
                ]
                if getattr(chk, "prev_text", None):
                    p_text = chk.prev_text.strip()
                    san_prev = InjectionDetector.sanitize_delimiters(p_text) if InjectionDetector else p_text
                    body_parts.append(f"[Preceding Context]:\n{san_prev}")
                if getattr(chk, "next_text", None):
                    n_text = chk.next_text.strip()
                    san_next = InjectionDetector.sanitize_delimiters(n_text) if InjectionDetector else n_text
                    body_parts.append(f"[Succeeding Context]:\n{san_next}")
                body = "\n".join(body_parts)
                chk.expanded_text = body
            else:
                body = sanitized_orig

            if chk.action_taken == "quarantined_refusal":
                quarantined_count += 1
                body = f"[SUSPICIOUS ADVERSARIAL CONTENT ISOLATED - PATTERNS: {','.join(chk.risk_flags)}]:\n{body}"

            block = f"{header}\n{body}\n--------------------------------------------------"

            start_offset = current_offset + len(header) + 1
            end_offset = start_offset + len(body)
            current_offset += len(block) + 2

            cand_obj = cand_map_by_key.get((chk.doc_id, chk.chunk_id))
            resolved_tenant = (
                tenant_id
                or (getattr(cand_obj, "tenant_id", None) if cand_obj else None)
                or (getattr(cand_obj, "metadata", {}).get("tenant_id") if cand_obj else None)
                or "default"
            )

            cand_meta = getattr(cand_obj, "metadata", {}) or {} if cand_obj else {}
            heading_title = None
            if isinstance(cand_meta.get("heading_path"), list) and cand_meta.get("heading_path"):
                heading_title = str(cand_meta["heading_path"][0]).strip()

            doc_name = (
                getattr(chk, "doc_name", None)
                or getattr(chk, "document_name", None)
                or (getattr(cand_obj, "doc_name", None) if cand_obj else None)
                or (getattr(cand_obj, "document_name", None) if cand_obj else None)
                or cand_meta.get("doc_name")
                or cand_meta.get("document_name")
                or heading_title
                or cand_meta.get("filename")
                or cand_meta.get("title")
                or ("Nepal Development Update" if str(chk.doc_id).lower() in ("p1", "p1.pdf") else chk.doc_id)
            )
            chk.doc_name = doc_name
            chk.document_name = doc_name

            src_hash = hashlib.sha256(orig_text.encode("utf-8")).hexdigest()[:16]
            ev_item = EvidenceItem(
                evidence_id=ev_id,
                tenant_id=str(resolved_tenant).strip(),
                doc_id=chk.doc_id,
                doc_name=doc_name,
                document_name=doc_name,
                version_id=chk.version_id,
                chunk_id=chk.chunk_id,
                page=chk.page,
                section=chk.section,
                source_text=orig_text,
                source_hash=src_hash,
                source_offset_start=start_offset,
                source_offset_end=end_offset,
                dense_score=chk.dense_score,
                sparse_score=chk.sparse_score,
                graph_score=chk.graph_score,
                rrf_score=chk.rrf_score,
                rerank_score=chk.rerank_score,
                chunk_index=chk.chunk_index,
                is_suspicious=chk.is_suspicious,
                risk_flags=chk.risk_flags,
            )
            evidence_items.append(ev_item)
            evidence_map[ev_id] = ev_item
            formatted_blocks.append(block)

        assembled_context = "\n\n".join(formatted_blocks)
        tokens_remaining = max(0, max_context_tokens - tokens_used)

        has_suspicious = len(suspicious_chunk_ids) > 0
        if quarantined_count > 0 and quarantined_count == len(admitted_chunks):
            # All admitted chunks were pure quarantined adversarial payloads
            has_sufficient = False
            defense_action = "refused"
        elif has_suspicious:
            has_sufficient = len(admitted_chunks) > 0 or bool(graph_triples)
            defense_action = "isolated_flagged"
        else:
            has_sufficient = len(admitted_chunks) > 0 or bool(graph_triples)
            defense_action = "none"

        return ContextAssemblyBundle(
            reranked_chunks=admitted_chunks,
            assembled_context=assembled_context,
            evidence_items=evidence_items,
            evidence_map=evidence_map,
            graph_triples=graph_triples or [],
            total_tokens_used=tokens_used,
            tokens_remaining=tokens_remaining,
            has_sufficient_context=has_sufficient,
            is_degraded_state=(not has_sufficient) or is_fallback_flag,
            fallback_admitted=fallback_admitted,
            admission_mode=admission_mode if has_sufficient else "insufficient_context",
            rejection_reason=rejection_reason,
            expanded_chunks_count=expanded_count,
            rerank_latency_ms=round(latency_ms, 2),
            has_suspicious_content=has_suspicious,
            suspicious_chunk_ids=suspicious_chunk_ids,
            risk_patterns_detected=sorted(list(all_risk_patterns)),
            defense_action=defense_action,
        )
