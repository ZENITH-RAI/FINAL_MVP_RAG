"""
Specialized Markdown Table parsing and chunking for Phase 2.

Ensures tables are treated as first-class citizens in RAG:
1. Tables within size limits (plus adaptive headroom) are preserved 100% intact as atomic units.
2. If an oversized table must be split, it is split strictly by rows, and the
   full table header, bound caption, and separator are replicated on EVERY resulting sub-chunk.
"""

import re
from typing import Callable, Optional, Tuple


def is_markdown_table(text: str) -> bool:
    """
    Checks if a block of text is a standard Markdown pipe table,
    optionally preceded by a table caption or page anchor.
    Requires at least a header row and a delimiter row (|---|---|).
    """
    if not text:
        return False
    lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
    if len(lines) < 2:
        return False

    # Find the first line that starts and ends with '|'
    start_idx = 0
    while start_idx < len(lines) and not (lines[start_idx].startswith("|") and lines[start_idx].endswith("|")):
        start_idx += 1

    if start_idx >= len(lines) - 1:
        return False

    delimiter_pattern = r"^\|(?:\s*:?-+:?\s*\|)+$"
    return bool(re.match(delimiter_pattern, lines[start_idx + 1]))


def extract_table_components(table_text: str) -> Tuple[str, list[str]]:
    """
    Splits a Markdown table into its header block (including any bound caption
    and page anchors, table header row, and separator row) and individual data rows.

    Returns:
        (header_block_string, list_of_data_row_strings)
    """
    lines = [line.rstrip() for line in table_text.strip().split("\n") if line.strip()]
    if len(lines) < 2:
        return table_text.strip(), []

    # Find the first pipe line
    table_start_idx = 0
    while table_start_idx < len(lines) and not (
        lines[table_start_idx].strip().startswith("|") and lines[table_start_idx].strip().endswith("|")
    ):
        table_start_idx += 1

    if table_start_idx >= len(lines) - 1:
        return table_text.strip(), []

    caption_part = "\n".join(lines[:table_start_idx]).strip()
    table_hdr = f"{lines[table_start_idx]}\n{lines[table_start_idx + 1]}"

    if caption_part:
        header_block = f"{caption_part}\n\n{table_hdr}"
    else:
        header_block = table_hdr

    data_rows = lines[table_start_idx + 2:]
    return header_block, data_rows


def split_table_by_rows(
    table_text: str,
    max_tokens: int,
    heading_context: str = "",
    count_fn: Optional[Callable[[str], int]] = None,
    headroom_tokens: int = 400,
) -> list[str]:
    """
    Splits a large Markdown table across rows while repeating the table header
    (and any bound caption) and separator on every single sub-chunk.

    Uses adaptive token headroom (max_tokens + headroom_tokens) so wide tables
    are packed into multi-row comparison chunks instead of slicing into 1 row per chunk.
    """
    if count_fn is None:
        from .tokens import count_tokens as count_fn

    effective_limit = max_tokens + headroom_tokens
    full_candidate = f"{heading_context}\n\n{table_text}".strip() if heading_context else table_text.strip()
    if count_fn(full_candidate) <= effective_limit:
        return [table_text.strip()]

    header_block, data_rows = extract_table_components(table_text)
    if not data_rows:
        # Table has no data rows (only header)
        return [table_text.strip()]

    # Calculate token cost of heading context + table header block (including caption)
    prefix = f"{heading_context}\n\n{header_block}\n" if heading_context else f"{header_block}\n"
    prefix_cost = count_fn(prefix)
    row_budget = max(effective_limit - prefix_cost, 80)

    sub_chunks: list[str] = []
    current_rows: list[str] = []
    current_tokens = 0

    for row in data_rows:
        row_tokens = count_fn(row + "\n")
        if current_rows and (current_tokens + row_tokens > row_budget):
            # Finalize current table sub-chunk
            table_chunk = f"{header_block}\n" + "\n".join(current_rows)
            sub_chunks.append(table_chunk)
            current_rows = [row]
            current_tokens = row_tokens
        else:
            current_rows.append(row)
            current_tokens += row_tokens

    if current_rows:
        table_chunk = f"{header_block}\n" + "\n".join(current_rows)
        sub_chunks.append(table_chunk)

    return sub_chunks
