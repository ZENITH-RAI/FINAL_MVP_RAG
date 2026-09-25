"""
Day 3: Standalone Metadata Enrichment Module for Production RAG.

Transforms raw semantic chunks (list[str]) into metadata-enriched chunks (list[dict]).

The module strictly preserves original chunk text (zero corruption/rewriting)
while attaching deterministic structural and hierarchical metadata for retrieval,
filtering, and debugging.
"""

from typing import Any, Dict, List, Optional, Tuple

from .extractors import (
    classify_content_type,
    count_tokens,
    detect_code_blocks,
    detect_lists,
    detect_tables,
    extract_headings_from_text,
    extract_page_markers,
    extract_table_caption_and_name,
    is_reference_content,
)

try:
    from core.provenance import compute_content_hash
    from core.token_counter import analyze_chunk_distribution, count_tokens as count_tokens_core
except Exception:
    import hashlib
    def compute_content_hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    def count_tokens_core(text: str, apply_headroom: bool = False, **kwargs) -> int:
        return count_tokens(text)
    def analyze_chunk_distribution(chunks: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        return {}


def _update_hierarchy_stack(
    stack: List[Tuple[int, str]],
    headings: List[Tuple[int, str]],
) -> List[Tuple[int, str]]:
    """
    Updates the active document hierarchy stack with newly encountered headings.
    Follows standard Markdown nesting rules:
    When a heading of level L is encountered, all active levels >= L are popped,
    and (L, title) is appended.
    """
    new_stack = list(stack)
    for level, title in headings:
        # Pop all deeper or equal levels
        while new_stack and new_stack[-1][0] >= level:
            new_stack.pop()
        new_stack.append((level, title))
    return new_stack


def add_metadata(
    chunks: List[str],
    doc_metadata: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Enriches a list of Markdown chunks with deterministic, retrieval-enhancing metadata.

    Args:
        chunks: List of chunk text strings produced by the chunking stage.
        doc_metadata: Optional dictionary of document-level metadata (e.g. doc_id, source)
                      provided by upstream ingestion. Does NOT fabricate values if omitted.

    Returns:
        A list of structured dictionary items:
        [
            {
                "text": str,  # Exact unmodified chunk string
                "metadata": {
                    "chunk_id": str,             # Deterministic identifier, e.g. 'chunk_000001'
                    "chunk_index": int,          # 0-based index in input sequence
                    "total_chunks": int,         # Total chunks in document
                    "prev_chunk_id": str | None, # Preceding chunk ID (null at start)
                    "next_chunk_id": str | None, # Succeeding chunk ID (null at end)
                    "page": int | None,          # Document page number
                    "page_span": list[int],      # [start_page, end_page] span
                    "section": str | None,       # Innermost section name, e.g. 'Revenue'
                    "heading_path": list[str],   # Hierarchy path from document root to leaf section
                    "heading_level": int | None, # Heading level of innermost section (1-6)
                    "content_type": str,         # 'text', 'table', 'list', 'heading', 'code', 'mixed'
                    "content_subtype": str | None, # 'references' for bibliography
                    "is_reference": bool,        # True if chunk is a bibliography reference
                    "token_count": int,          # Number of tokens (cl100k_base standard)
                    "char_count": int,           # Raw character count
                    "has_table": bool,           # Whether a Markdown pipe table is present
                    "table_count": int,          # Number of tables detected
                    "table_rows": int | None,    # Total rows across detected tables (or None)
                    "table_cols": int | None,    # Maximum columns across detected tables (or None)
                    "table_name": str | None,    # Table identifier e.g. 'Table 1'
                    "table_caption": str | None, # Extracted table caption text
                    "has_list": bool,            # Whether list items are present
                    "has_code": bool,            # Whether fenced code blocks are present
                    ... [any user-supplied doc_metadata keys]
                }
            },
            ...
        ]
    """
    # Defensive input validation
    if chunks is None:
        return []
    if not isinstance(chunks, list):
        raise TypeError(f"Expected chunks to be a list, got {type(chunks).__name__}")

    if not chunks:
        return []

    total_chunks = len(chunks)
    enriched_chunks: List[Dict[str, Any]] = []

    # Pre-scan for page markers across the document
    all_pages_in_doc = [p for c in chunks if isinstance(c, str) for p in extract_page_markers(c)]
    has_doc_pages = len(all_pages_in_doc) > 0
    current_page: Optional[int] = all_pages_in_doc[0] if has_doc_pages else None

    # Active document heading hierarchy stack: [(level, title), ...]
    active_hierarchy: List[Tuple[int, str]] = []

    for idx, raw_chunk in enumerate(chunks):
        # Guarantee chunk text remains a string and is preserved exactly
        chunk_text = raw_chunk if isinstance(raw_chunk, str) else str(raw_chunk)

        # 1. Deterministic chunk identity & neighbor pointers
        chunk_id = f"chunk_{idx + 1:06d}"
        chunk_index = idx
        prev_chunk_id = f"chunk_{idx:06d}" if idx > 0 else None
        next_chunk_id = f"chunk_{idx + 2:06d}" if idx < total_chunks - 1 else None

        # 2. Sequential Page Tracking
        chunk_pages = extract_page_markers(chunk_text)
        if chunk_pages:
            stripped = chunk_text.strip()
            starts_with_page = stripped.startswith("<!--") and "page:" in stripped[:20]
            if starts_with_page or current_page is None:
                start_page = chunk_pages[0]
            else:
                start_page = current_page
            end_page = chunk_pages[-1]
            current_page = chunk_pages[-1]
            chunk_page = start_page
            chunk_page_span = [start_page, end_page]
        elif current_page is not None:
            chunk_page = current_page
            chunk_page_span = [current_page, current_page]
        else:
            chunk_page = None
            chunk_page_span = []

        # 3. Token & Character metrics
        token_count = count_tokens_core(chunk_text, apply_headroom=False)
        token_headroom_count = count_tokens_core(chunk_text, apply_headroom=True)
        char_count = len(chunk_text)
        raw_hash = compute_content_hash(chunk_text)

        # 4. Extract structural features
        headings_in_chunk = extract_headings_from_text(chunk_text)
        has_table, table_count, table_rows, table_cols, table_line_indices = detect_tables(chunk_text)
        has_list, list_item_count, list_line_indices = detect_lists(chunk_text)
        has_code, code_block_count, code_line_indices = detect_code_blocks(chunk_text)

        # 5. Table Name & Caption extraction
        if has_table:
            table_name, table_caption = extract_table_caption_and_name(chunk_text)
        else:
            table_name = None
            table_caption = None

        # 6. Heading and hierarchy resolution
        if headings_in_chunk:
            active_hierarchy = _update_hierarchy_stack(active_hierarchy, headings_in_chunk)
            chunk_heading_path = [title for _, title in active_hierarchy]
            chunk_section = active_hierarchy[-1][1] if active_hierarchy else None
            chunk_heading_level = active_hierarchy[-1][0] if active_hierarchy else None
        else:
            chunk_heading_path = [title for _, title in active_hierarchy]
            chunk_section = active_hierarchy[-1][1] if active_hierarchy else None
            chunk_heading_level = active_hierarchy[-1][0] if active_hierarchy else None

        # 7. Semantic Reference & Bibliography tagging
        is_ref = is_reference_content(chunk_section, chunk_heading_path, chunk_text)
        is_reference = is_ref
        content_subtype = "references" if is_ref else None

        # 8. Classify content type
        content_type = classify_content_type(
            text=chunk_text,
            has_table=has_table,
            has_list=has_list,
            has_code=has_code,
            has_headings=bool(headings_in_chunk),
            table_line_indices=table_line_indices,
            list_line_indices=list_line_indices,
            code_line_indices=code_line_indices,
        )

        # 9. Build clean metadata dictionary
        metadata: Dict[str, Any] = {
            "chunk_id": chunk_id,
            "chunk_index": chunk_index,
            "total_chunks": total_chunks,
            "prev_chunk_id": prev_chunk_id,
            "next_chunk_id": next_chunk_id,
            "page": chunk_page,
            "page_span": chunk_page_span,
            "section": chunk_section,
            "heading_path": list(chunk_heading_path),
            "heading_level": chunk_heading_level,
            "content_type": content_type,
            "content_subtype": content_subtype,
            "is_reference": is_reference,
            "token_count": token_count,
            "token_headroom_count": token_headroom_count,
            "char_count": char_count,
            "raw_text_hash": raw_hash,
            "has_table": has_table,
            "table_count": table_count,
            "table_rows": table_rows,
            "table_cols": table_cols,
            "table_name": table_name,
            "table_caption": table_caption,
            "has_list": has_list,
            "has_code": has_code,
        }

        # 10. Safely merge any provided document-level metadata without overriding chunk keys
        if doc_metadata and isinstance(doc_metadata, dict):
            for k, v in doc_metadata.items():
                if k not in metadata:
                    metadata[k] = v

        # 11. Exact content preservation
        enriched_chunks.append({
            "text": chunk_text,
            "metadata": metadata,
        })

    # 12. Analyze size distribution and flag limit violations across all chunks
    max_limit = (doc_metadata.get("max_chunk_tokens") if doc_metadata else None) or 512
    analyze_chunk_distribution(enriched_chunks, max_token_limit=max_limit)

    return enriched_chunks
