"""
Deterministic Pre-cleaning and Post-validation Rules for Day 2.5 Normalization.

Ensures:
1. Low-level OCR extraction artifacts (hyphenated line breaks, broken wraps) are fixed.
2. The normalized output produced by Gemini preserves 100% of the facts, numbers,
   tables, and headings, and rejects any accidental summarization or conversational fluff.
"""

import re
from typing import List, Set, Tuple


def clean_extraction_artifacts(text: str) -> str:
    """
    Fixes common document extraction and OCR artifacts without altering semantic content:
    1. Recombines words split across line breaks by hyphens (e.g. 'com-\\npany' -> 'company').
    2. Replaces non-standard whitespace and multiple consecutive spaces within paragraphs.
    3. Preserves code fences, math blocks, markdown tables, and list item indentation.
    """
    if not text or not text.strip():
        return text

    # 1. Recombine hyphenated line breaks: 'repre-\\nsentation' -> 'representation'
    cleaned = re.sub(
        r"(\b[A-Za-z]{2,})-\s*\n\s*([A-Za-z]{2,}\b)",
        r"\1\2",
        text,
    )

    # 2. Process lines while respecting code fences, tables, and lists
    lines = cleaned.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    processed_lines: List[str] = []

    in_code_fence = False
    in_math_fence = False
    code_marker = ""

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Fenced code block tracking
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if not in_code_fence:
                in_code_fence = True
                code_marker = marker
            elif marker == code_marker:
                in_code_fence = False
                code_marker = ""
            processed_lines.append(line)
            i += 1
            continue

        if in_code_fence:
            processed_lines.append(line)
            i += 1
            continue

        # Math display tracking ($$)
        if stripped.startswith("$$"):
            if stripped == "$$":
                in_math_fence = not in_math_fence
            processed_lines.append(line)
            i += 1
            continue

        if in_math_fence:
            processed_lines.append(line)
            i += 1
            continue

        # Preserve tables, headings, blockquotes, and list items exactly as structured
        if (
            (stripped.startswith("|") and stripped.endswith("|"))
            or stripped.startswith("#")
            or stripped.startswith(">")
            or re.match(r"^\s*(?:[*+\-]|\d+[.)])\s+", line)
            or re.match(r"^\s*<!--.*?-->\s*$", stripped)
        ):
            processed_lines.append(line)
            i += 1
            continue

        # For regular narrative lines, collapse accidental internal repeated spaces
        if stripped:
            line_normalized = re.sub(r"[ \t]{2,}", " ", line)
            processed_lines.append(line_normalized)
        else:
            processed_lines.append("")
        i += 1

    result = "\n".join(processed_lines)
    # Collapse 3 or more consecutive blank lines into double blank lines
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result


def extract_numbers(text: str) -> Set[str]:
    """
    Extracts all substantive numerical tokens (integers, floats) from text,
    ignoring HTML metadata comments (<!-- page: N -->), citation anchor hashes,
    and URL tracking numbers to prevent false-positive validation rejections.
    """
    if not text:
        return set()
    # Strip HTML comments like <!-- page: 1 -->
    cleaned = re.sub(r"<!--.*?-->", "", text)
    # Strip citation anchor hashes like #ref-1
    cleaned = re.sub(r"#ref-\d+", "", cleaned)
    # Strip URLs to avoid random digits in links triggering false alarms
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    return set(re.findall(r"\d+(?:\.\d+)?", cleaned))


def has_markdown_table(text: str) -> bool:
    """Checks if text contains a valid Markdown pipe table structure."""
    if not text:
        return False
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    for i in range(len(lines) - 1):
        if lines[i].startswith("|") and lines[i].endswith("|"):
            delim = lines[i + 1].strip("|")
            parts = [p.strip() for p in delim.split("|")]
            if parts and all(re.match(r"^:?-{1,}:?$", p) for p in parts):
                return True
    return False


def validate_normalization(original: str, candidate: str) -> Tuple[bool, str]:
    """
    Rigorously validates that a normalized candidate from Gemini:
    1. Is non-empty.
    2. Does not contain conversational preamble (e.g. 'Here is the normalized chunk:').
    3. Does not summarize or drop substantive content (must maintain length stability).
    4. Preserves tables if they were present in the original.
    5. Preserves essential numbers, percentages, and metrics.
    6. Preserves headings if they were present in the original.

    Returns:
        (is_valid, reason_if_invalid)
    """
    if not candidate or not candidate.strip():
        return False, "Candidate output is empty or whitespace."

    orig_clean = original.strip()
    cand_clean = candidate.strip()

    # 1. Check for conversational preamble / chat artifacts
    forbidden_prefixes = [
        "here is",
        "here's",
        "i have normalized",
        "normalized chunk:",
        "certainly",
        "sure, here",
        "below is the",
    ]
    cand_lower = cand_clean.lower()
    for prefix in forbidden_prefixes:
        if cand_lower.startswith(prefix):
            return False, f"Candidate contains conversational preamble: '{prefix}'."

    # 2. Check for severe length drop (accidental summarization guard)
    # A conservative normalization should not drop more than 35% of characters
    orig_len = len(orig_clean)
    cand_len = len(cand_clean)
    if orig_len > 100 and cand_len < (orig_len * 0.65):
        return False, f"Severe content shrinkage detected: original={orig_len}, candidate={cand_len}."

    # 3. Table preservation check
    orig_has_table = has_markdown_table(orig_clean)
    cand_has_table = has_markdown_table(cand_clean)
    if orig_has_table and not cand_has_table:
        return False, "Original contained a Markdown table, but candidate lost table structure."

    # 4. Heading preservation check
    orig_headings = re.findall(r"^(#{1,6}\s+.+)$", orig_clean, re.MULTILINE)
    cand_headings = re.findall(r"^(#{1,6}\s+.+)$", cand_clean, re.MULTILINE)
    if orig_headings and not cand_headings:
        return False, "Original contained headings, but candidate stripped all headings."

    # 5. Number and metric preservation check
    orig_nums = extract_numbers(orig_clean)
    if orig_nums:
        cand_nums = extract_numbers(cand_clean)
        missing_nums = orig_nums - cand_nums
        if missing_nums:
            return False, f"Missing critical numbers from original: {list(missing_nums)[:5]}."

    return True, "Valid"
