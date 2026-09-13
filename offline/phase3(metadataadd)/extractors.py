"""
Extractors and Markdown Structural Analyzers for Day 3 Metadata Enrichment.

Provides deterministic, zero-dependency parsing utilities for:
- Heading hierarchy and breadcrumbs extraction
- Markdown pipe table detection, row/col counting, and caption binding
- Markdown list item detection (bullet and numbered)
- Fenced code block detection
- Semantic content type classification (text, table, list, code, heading, mixed)
"""

import re
from typing import List, Optional, Set, Tuple


def clean_heading_title(raw_title: str) -> str:
    """
    Cleans markdown formatting and artifacts from a heading title line.

    Examples:
        '## Abstract ##' -> 'Abstract'
        '**1. Introduction**' -> '1. Introduction'
        '[References](#ref-1)' -> 'References'
        '`MyClass` Overview' -> 'MyClass Overview'
    """
    t = raw_title.strip()
    # Strip leading heading hashes if accidentally included
    t = re.sub(r"^#{1,6}\s*", "", t)
    # Strip trailing closing # markers (e.g. "## Title ##")
    t = re.sub(r"\s*#+\s*$", "", t).strip()
    # Strip markdown links e.g. [Title](#anchor) -> Title
    t = re.sub(r"\[([^\]]+)\]\([^\)]*\)", r"\1", t)
    # Strip bold / strong emphasis (**text** or __text__)
    t = re.sub(r"(\*\*|__)(.*?)\1", r"\2", t)
    # Strip italic emphasis (*text* or _text_)
    t = re.sub(r"(\*|_)(.*?)\1", r"\2", t)
    # Strip inline code formatting `code`
    t = re.sub(r"`([^`]+)`", r"\1", t)
    # Strip image links e.g. ![alt](url)
    t = re.sub(r"!\[[^\]]*\]\([^\)]*\)", "", t)
    # Strip html comments e.g. <!-- page: 1 -->
    t = re.sub(r"<!--.*?-->", "", t)
    return t.strip()


# ==============================================================================
# Token and Character Metrics
# ==============================================================================

try:
    import tiktoken

    _TIKTOKEN_ENC = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        """Counts tokens using cl100k_base (OpenAI/RAG standard) via tiktoken."""
        if not text:
            return 0
        return len(_TIKTOKEN_ENC.encode(text, disallowed_special=()))

except Exception:
    _BPE_PATTERN = re.compile(
        r"'(?:[sdmt]|ll|ve|re)|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]|[a-zA-Z0-9]+|[^\s\w]|\s+",
        re.UNICODE,
    )

    def count_tokens(text: str) -> int:
        """Fallback zero-dependency BPE approximation within 3-5% of cl100k."""
        if not text:
            return 0
        return len(_BPE_PATTERN.findall(text))


# ==============================================================================
# Page Extraction Utilities
# ==============================================================================

_PAGE_REGEX = re.compile(r"<!--\s*page:\s*(\d+)\s*-->", re.IGNORECASE)


def extract_page_markers(text: str) -> List[int]:
    """Finds all <!-- page: N --> page numbers in the text in order."""
    if not text:
        return []
    return [int(m) for m in _PAGE_REGEX.findall(text)]


# ==============================================================================
# Table Caption & Name Extraction Utilities
# ==============================================================================

_TABLE_CAPTION_REGEX = re.compile(
    r"^(?:Table|TABLE)\s*([0-9A-Za-z\.\-]+)\s*[:.\-—]\s*(.*)$",
    re.MULTILINE,
)


def extract_table_caption_and_name(text: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Extracts table name (e.g. 'Table 1') and caption string from chunk text.

    Returns:
        (table_name, table_caption) or (None, None)
    """
    if not text:
        return None, None

    match = _TABLE_CAPTION_REGEX.search(text)
    if match:
        table_num = match.group(1).strip().rstrip(".")
        table_name = f"Table {table_num}"
        caption_body = match.group(2).strip()
        return table_name, caption_body

    return None, None


# ==============================================================================
# Semantic Reference & Bibliography Detection
# ==============================================================================

def is_reference_content(
    section: Optional[str],
    heading_path: List[str],
    text: str,
) -> bool:
    """
    Determines if chunk belongs to a references/bibliography section or citation list.
    """
    ref_keywords = ["reference", "bibliography", "works cited", "citations"]
    if section and any(k in section.lower() for k in ref_keywords):
        return True

    if any(any(k in h.lower() for k in ref_keywords) for h in heading_path):
        return True

    if 'id="ref-' in text or 'id="citation-' in text:
        return True

    return False


def extract_headings_from_text(text: str) -> List[Tuple[int, str]]:
    """
    Extracts all ATX markdown headings from text outside fenced code blocks and math fences.

    Returns:
        List of (level, clean_title) tuples in order of appearance.
    """
    if not text or not text.strip():
        return []

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    headings: List[Tuple[int, str]] = []

    in_code_fence = False
    in_math_fence = False
    code_marker = ""

    heading_pattern = re.compile(r"^(#{1,6})\s+(.+)$")

    for line in lines:
        stripped = line.strip()

        # Check fenced code blocks (``` or ~~~)
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if not in_code_fence:
                in_code_fence = True
                code_marker = marker
            elif marker == code_marker:
                in_code_fence = False
                code_marker = ""
            continue

        if in_code_fence:
            continue

        # Check display math ($$)
        if stripped.startswith("$$"):
            if stripped == "$$":
                in_math_fence = not in_math_fence
            continue

        if in_math_fence:
            continue

        match = heading_pattern.match(stripped)
        if match:
            level = len(match.group(1))
            raw_title = match.group(2).strip()
            clean_title = clean_heading_title(raw_title)
            if clean_title:
                headings.append((level, clean_title))

    return headings


def is_table_delimiter_row(line: str) -> bool:
    """
    Determines if a stripped line is a valid Markdown pipe table delimiter row.
    E.g. |---|---| or |:---|:---:|---:| or | - | - |
    """
    s = line.strip()
    if not s or "|" not in s:
        return False
    inner = s.strip("|")
    parts = inner.split("|")
    if not parts:
        return False
    for p in parts:
        p_clean = p.strip()
        if not re.match(r"^:?-{1,}:?$", p_clean):
            return False
    return True


def detect_tables(text: str) -> Tuple[bool, int, Optional[int], Optional[int], Set[int]]:
    """
    Inspects text for Markdown pipe tables outside code/math fences.

    Returns:
        (has_table, table_count, table_rows, table_cols, table_line_indices)
        - has_table: True if at least one table is detected
        - table_count: Number of tables detected
        - table_rows: Total rows across all tables (including header row) or None
        - table_cols: Maximum number of columns across all tables or None
        - table_line_indices: Set of 0-based line indices that belong to tables or bound captions
    """
    if not text or not text.strip():
        return False, 0, None, None, set()

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    in_code_fence = False
    in_math_fence = False
    code_marker = ""

    non_code_indices: List[int] = []
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if not in_code_fence:
                in_code_fence = True
                code_marker = marker
            elif marker == code_marker:
                in_code_fence = False
                code_marker = ""
            continue
        if in_code_fence:
            continue
        if stripped.startswith("$$"):
            if stripped == "$$":
                in_math_fence = not in_math_fence
            continue
        if in_math_fence:
            continue
        non_code_indices.append(idx)

    tables_found: List[Tuple[int, int]] = []
    table_line_indices: Set[int] = set()

    k = 0
    while k < len(non_code_indices):
        idx = non_code_indices[k]
        line = lines[idx].strip()

        if is_table_delimiter_row(line):
            # The previous non-empty non-code line MUST be the header row
            header_k = k - 1
            while header_k >= 0 and not lines[non_code_indices[header_k]].strip():
                header_k -= 1

            if header_k >= 0 and "|" in lines[non_code_indices[header_k]]:
                header_idx = non_code_indices[header_k]
                table_line_indices.add(header_idx)
                table_line_indices.add(idx)

                # Check if there is a bound caption immediately before the header row
                caption_k = header_k - 1
                while caption_k >= 0 and not lines[non_code_indices[caption_k]].strip():
                    caption_k -= 1
                if caption_k >= 0:
                    cand_caption = lines[non_code_indices[caption_k]].strip()
                    if re.match(r"^(?:Table|TABLE)\s*[\d\w\.\-]+\s*[:.\-—]", cand_caption):
                        table_line_indices.add(non_code_indices[caption_k])

                # Determine columns from delimiter row
                inner = line.strip("|")
                cols = len(inner.split("|"))

                # Count data rows following the delimiter row
                data_rows = 0
                next_k = k + 1
                while next_k < len(non_code_indices):
                    next_idx = non_code_indices[next_k]
                    next_line = lines[next_idx].strip()
                    if not next_line or "|" not in next_line:
                        break
                    if is_table_delimiter_row(next_line):
                        break
                    table_line_indices.add(next_idx)
                    data_rows += 1
                    next_k += 1

                total_rows = 1 + data_rows
                tables_found.append((total_rows, cols))
                k = next_k
                continue
        k += 1

    if not tables_found:
        return False, 0, None, None, set()

    table_count = len(tables_found)
    total_rows = sum(r for r, _ in tables_found)
    max_cols = max(c for _, c in tables_found)
    return True, table_count, total_rows, max_cols, table_line_indices


def detect_lists(text: str) -> Tuple[bool, int, Set[int]]:
    """
    Detects bullet and numbered Markdown list items outside code/math fences and tables.

    Returns:
        (has_list, list_item_count, list_line_indices)
    """
    if not text or not text.strip():
        return False, 0, set()

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    in_code_fence = False
    in_math_fence = False
    code_marker = ""

    list_item_count = 0
    list_line_indices: Set[int] = set()

    list_pattern = re.compile(r"^\s*(?:[*+\-]|\d+[.)])\s+\S+")
    hr_pattern = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if not in_code_fence:
                in_code_fence = True
                code_marker = marker
            elif marker == code_marker:
                in_code_fence = False
                code_marker = ""
            continue
        if in_code_fence:
            continue
        if stripped.startswith("$$"):
            if stripped == "$$":
                in_math_fence = not in_math_fence
            continue
        if in_math_fence:
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            continue

        if stripped.startswith("#"):
            continue

        if hr_pattern.match(stripped):
            continue

        if list_pattern.match(line):
            list_item_count += 1
            list_line_indices.add(idx)

    return list_item_count > 0, list_item_count, list_line_indices


def detect_code_blocks(text: str) -> Tuple[bool, int, Set[int]]:
    """
    Detects fenced code blocks (``` or ~~~).

    Returns:
        (has_code, code_block_count, code_line_indices)
    """
    if not text or not text.strip():
        return False, 0, set()

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    in_code_fence = False
    code_marker = ""
    block_count = 0
    code_line_indices: Set[int] = set()

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            code_line_indices.add(idx)
            if not in_code_fence:
                in_code_fence = True
                code_marker = marker
                block_count += 1
            elif marker == code_marker:
                in_code_fence = False
                code_marker = ""
            continue

        if in_code_fence:
            code_line_indices.add(idx)

    return block_count > 0, block_count, code_line_indices


def classify_content_type(
    text: str,
    has_table: bool,
    has_list: bool,
    has_code: bool,
    has_headings: bool,
    table_line_indices: Set[int],
    list_line_indices: Set[int],
    code_line_indices: Set[int],
) -> str:
    """
    Deterministically classifies chunk content into:
    - 'text': Primarily narrative paragraphs
    - 'table': Chunk is primarily a table (with or without heading/caption)
    - 'list': Chunk is primarily list items
    - 'code': Chunk is primarily a fenced code block
    - 'heading': Chunk consists strictly of headings
    - 'mixed': Chunk combines multiple structural elements (e.g. text + table, table + list)
    """
    if not text or not text.strip():
        return "text"

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    # Identify lines that contain substantive narrative text
    narrative_line_count = 0
    hr_pattern = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
    figure_caption_pattern = re.compile(r"^\s*(?:\*|_)?(?:Figure|Fig\.)\s*[\d\w\.\-]+\s*[:.\-—]", re.IGNORECASE)
    diag_summary_pattern = re.compile(r"^\s*>\s*\*\*Diagram Summary:\*\*", re.IGNORECASE)

    for idx, line in enumerate(lines):
        if idx in table_line_indices or idx in list_line_indices or idx in code_line_indices:
            continue

        stripped = line.strip()
        if not stripped:
            continue

        # Skip headings
        if stripped.startswith("#"):
            continue

        # Skip HTML comments
        if stripped.startswith("<!--") and stripped.endswith("-->"):
            continue

        # Skip horizontal rules
        if hr_pattern.match(stripped):
            continue

        # Skip image embed lines
        if stripped.startswith("![") and stripped.endswith(")"):
            continue

        # Skip display math
        if stripped.startswith("$$"):
            continue

        # Skip standalone figure captions and diagram summaries (bound presentation elements)
        if figure_caption_pattern.match(stripped) or diag_summary_pattern.match(stripped):
            continue

        # Line has substantive narrative content
        narrative_line_count += 1

    has_text = narrative_line_count > 0

    present_types: List[str] = []
    if has_table:
        present_types.append("table")
    if has_list:
        present_types.append("list")
    if has_code:
        present_types.append("code")
    if has_text:
        present_types.append("text")

    if not present_types:
        if has_headings:
            return "heading"
        return "text"

    if len(present_types) == 1:
        return present_types[0]

    return "mixed"
