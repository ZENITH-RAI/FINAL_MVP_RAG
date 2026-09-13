"""
Hierarchical Markdown Section Tree and Atomic Block Parser for Phase 2.

Constructs an Abstract Syntax Tree (AST) of Markdown sections based on heading
levels (# to ######), isolating paragraphs, tables, lists, display math, and code.
"""

from dataclasses import dataclass, field
import re
from typing import List, Optional
from .tables import is_markdown_table


@dataclass
class Section:
    """
    Represents a logical section in the Markdown document hierarchy.
    """

    level: int  # 0 for document root, 1 for #, 2 for ##, etc.
    title: str  # Section heading title (without # markers)
    raw_heading: str  # Full heading line, e.g. "## 3 Model Architecture"
    parent: Optional["Section"] = None
    blocks: List[str] = field(default_factory=list)  # Atomic content blocks in this section
    children: List["Section"] = field(default_factory=list)  # Direct sub-sections


def ends_with_terminal_punctuation(text: str) -> bool:
    """Checks if text ends with terminal punctuation (. ! ? etc.)."""
    stripped = text.strip()
    if not stripped:
        return True
    cleaned = re.sub(r"[\*_`\s]+$", "", stripped)
    return bool(re.search(r"([.!?][\"'’”)\]]*|-->|</a>)$", cleaned))


def is_float_or_anchor_block(text: str) -> bool:
    """Checks if a block is an image, diagram, footnote link, or page anchor."""
    s = text.strip()
    return (
        s.startswith("![")
        or s.startswith("<img")
        or s.startswith("<!-- image")
        or s.startswith("<!-- page:")
        or bool(re.match(r"^\d+\s+https?://", s))
    )


def rejoin_broken_sentence_blocks(blocks: List[str]) -> List[str]:
    """
    Rejoins narrative sentences that were severed in half across floating figures,
    images, or footnotes during PDF extraction.
    """
    result: List[str] = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        # If b is narrative text that ends without terminal punctuation
        if (
            not is_float_or_anchor_block(b)
            and not is_markdown_table(b)
            and not b.startswith("#")
            and not b.startswith("```")
            and not b.startswith("$$")
            and not ends_with_terminal_punctuation(b)
        ):
            # Look ahead across float blocks for continuation
            floats: List[str] = []
            j = i + 1
            while j < len(blocks) and is_float_or_anchor_block(blocks[j]):
                floats.append(blocks[j])
                j += 1
            if j < len(blocks):
                cand = blocks[j]
                cand_clean = cand.strip()
                # If cand starts with lowercase or continuation punctuation, it completes b's sentence
                if cand_clean and (cand_clean[0].islower() or cand_clean.startswith(",") or cand_clean.startswith(";")):
                    b = f"{b} {cand}"
                    result.append(b)
                    result.extend(floats)
                    i = j + 1
                    continue

        result.append(b)
        i += 1

    return result


def parse_markdown_to_tree(markdown_text: str) -> Section:
    """
    Parses a Markdown document into a tree of hierarchical Section nodes.
    Safely ignores heading markers (#) that appear inside fenced code blocks
    or math display blocks ($$).
    """
    root = Section(level=0, title="", raw_heading="")
    if not markdown_text or not markdown_text.strip():
        return root

    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    active_stack: List[Section] = [root]
    section_raw_lines: dict[int, List[str]] = {id(root): []}

    in_code_fence = False
    in_math_fence = False
    code_fence_marker = ""

    heading_regex = re.compile(r"^(#{1,6})\s+(.+)$")

    for line in lines:
        stripped = line.strip()

        # Track code fences (``` or ~~~)
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if not in_code_fence:
                in_code_fence = True
                code_fence_marker = marker
            elif marker == code_fence_marker:
                in_code_fence = False
                code_fence_marker = ""
            section_raw_lines[id(active_stack[-1])].append(line)
            continue

        if in_code_fence:
            section_raw_lines[id(active_stack[-1])].append(line)
            continue

        # Track display math fences ($$)
        if stripped.startswith("$$"):
            if stripped == "$$":
                in_math_fence = not in_math_fence
            section_raw_lines[id(active_stack[-1])].append(line)
            continue

        if in_math_fence:
            section_raw_lines[id(active_stack[-1])].append(line)
            continue

        # Check for heading outside code/math fences
        match = heading_regex.match(stripped)
        if match:
            level = len(match.group(1))
            title = match.group(2).strip()
            raw_heading = f"{'#' * level} {title}"

            # Pop stack until we find a parent with level < current level
            while len(active_stack) > 1 and active_stack[-1].level >= level:
                active_stack.pop()

            parent = active_stack[-1]
            new_section = Section(
                level=level,
                title=title,
                raw_heading=raw_heading,
                parent=parent,
            )
            parent.children.append(new_section)
            active_stack.append(new_section)
            section_raw_lines[id(new_section)] = []
        else:
            section_raw_lines[id(active_stack[-1])].append(line)

    # Convert raw lines of each section into structured atomic blocks
    def _populate_blocks(sec: Section) -> None:
        raw_lines = section_raw_lines.get(id(sec), [])
        sec.blocks = extract_atomic_blocks(raw_lines)
        for child in sec.children:
            _populate_blocks(child)

    _populate_blocks(root)
    return root


def extract_atomic_blocks(lines: List[str]) -> List[str]:
    """
    Groups raw lines of a section into atomic semantic blocks:
    - Fenced code blocks
    - Math display blocks ($$...$$)
    - Markdown pipe tables (with bound preceding or succeeding captions)
    - List blocks (bulleted or numbered)
    - Blockquotes
    - Paragraphs
    """
    blocks: List[str] = []
    current_lines: List[str] = []

    def flush_current():
        nonlocal current_lines
        if current_lines:
            text = "\n".join(current_lines).strip()
            if text:
                blocks.append(text)
            current_lines = []

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # 1. Code fence start/end
        if stripped.startswith("```") or stripped.startswith("~~~"):
            flush_current()
            code_lines = [line]
            marker = stripped[:3]
            i += 1
            while i < len(lines):
                c_line = lines[i]
                code_lines.append(c_line)
                if c_line.strip().startswith(marker):
                    break
                i += 1
            blocks.append("\n".join(code_lines).strip())
            i += 1
            continue

        # 2. Math display block start/end ($$)
        if stripped.startswith("$$"):
            flush_current()
            math_lines = [line]
            if stripped != "$$" and stripped.endswith("$$") and len(stripped) > 2:
                # Single-line $$ ... $$ block
                blocks.append("\n".join(math_lines).strip())
                i += 1
                continue
            i += 1
            while i < len(lines):
                m_line = lines[i]
                math_lines.append(m_line)
                if m_line.strip().startswith("$$"):
                    break
                i += 1
            blocks.append("\n".join(math_lines).strip())
            i += 1
            continue

        # 3. Table caption preceding a table (e.g. Table 1. ... or *Table 1.* ...)
        if re.match(r"^(\*{0,2}|_{0,2})Table\s+\d+[:.]", stripped, re.IGNORECASE):
            # Gather caption lines
            caption_lines = [line]
            j = i + 1
            while (
                j < len(lines)
                and lines[j].strip()
                and not lines[j].strip().startswith("|")
                and not lines[j].strip().startswith("#")
            ):
                caption_lines.append(lines[j])
                j += 1
            # Skip blank lines and page anchors to check if table follows
            k = j
            page_anchors = []
            while k < len(lines) and (
                not lines[k].strip() or re.match(r"^<!--\s*page:\s*\d+\s*-->$", lines[k].strip())
            ):
                if lines[k].strip():
                    page_anchors.append(lines[k].strip())
                k += 1
            if k < len(lines) and lines[k].strip().startswith("|") and lines[k].strip().endswith("|"):
                table_lines = [lines[k]]
                m = k + 1
                while m < len(lines) and lines[m].strip().startswith("|") and lines[m].strip().endswith("|"):
                    table_lines.append(lines[m])
                    m += 1
                cand_tbl = "\n".join(table_lines)
                if is_markdown_table(cand_tbl):
                    pre_anchors = []
                    while current_lines and re.match(r"^<!--\s*page:\s*\d+\s*-->$", current_lines[-1].strip()):
                        pre_anchors.insert(0, current_lines.pop().strip())
                    flush_current()
                    caption_text = "\n".join(caption_lines).strip()
                    all_anchors = pre_anchors + page_anchors
                    page_prefix = ("\n\n".join(all_anchors) + "\n\n") if all_anchors else ""
                    blocks.append(f"{page_prefix}{caption_text}\n\n{cand_tbl.strip()}")
                    i = m
                    continue

        # 4. Table block (lines starting with | containing a delimiter row)
        if stripped.startswith("|") and stripped.endswith("|"):
            table_candidate = [line]
            j = i + 1
            while j < len(lines) and lines[j].strip().startswith("|") and lines[j].strip().endswith("|"):
                table_candidate.append(lines[j])
                j += 1
            candidate_text = "\n".join(table_candidate)
            if is_markdown_table(candidate_text):
                pre_anchors = []
                while current_lines and re.match(r"^<!--\s*page:\s*\d+\s*-->$", current_lines[-1].strip()):
                    pre_anchors.insert(0, current_lines.pop().strip())
                flush_current()
                page_prefix = ("\n\n".join(pre_anchors) + "\n\n") if pre_anchors else ""
                # Check if immediately followed by Table \d+ caption
                k = j
                while k < len(lines) and not lines[k].strip():
                    k += 1
                if k < len(lines) and re.match(r"^(\*{0,2}|_{0,2})Table\s+\d+[:.]", lines[k].strip(), re.IGNORECASE):
                    succ_caption_lines = [lines[k]]
                    m = k + 1
                    while (
                        m < len(lines)
                        and lines[m].strip()
                        and not lines[m].strip().startswith("|")
                        and not lines[m].strip().startswith("#")
                    ):
                        succ_caption_lines.append(lines[m])
                        m += 1
                    succ_caption = "\n".join(succ_caption_lines).strip()
                    blocks.append(f"{page_prefix}{succ_caption}\n\n{candidate_text.strip()}")
                    i = m
                    continue
                else:
                    blocks.append(f"{page_prefix}{candidate_text.strip()}".strip())
                    i = j
                    continue

        # 5. List block (consecutive list items or indented continuation lines)
        list_match = re.match(r"^(\s*)([-*+]|\d+[\.\)])\s+", line)
        if list_match:
            flush_current()
            list_lines = [line]
            i += 1
            while i < len(lines):
                next_line = lines[i]
                next_stripped = next_line.strip()
                # Empty line might be within a list or end of list
                if not next_stripped:
                    # Check if line following empty line is a list item
                    if i + 1 < len(lines) and re.match(r"^(\s*)([-*+]|\d+[\.\)])\s+", lines[i + 1]):
                        list_lines.append(next_line)
                        i += 1
                        continue
                    break
                # List item or indented line continues the list
                if (
                    re.match(r"^(\s*)([-*+]|\d+[\.\)])\s+", next_line)
                    or next_line.startswith("  ")
                    or next_line.startswith("\t")
                ):
                    list_lines.append(next_line)
                    i += 1
                else:
                    break
            blocks.append("\n".join(list_lines).strip())
            continue

        # 6. Blank line indicates paragraph boundary
        if not stripped:
            flush_current()
            i += 1
            continue

        # 7. Standard narrative line
        current_lines.append(line)
        i += 1

    flush_current()
    return rejoin_broken_sentence_blocks(blocks)


def get_heading_breadcrumbs(section: Section, max_depth: int = 4) -> List[str]:
    """
    Returns the list of raw heading strings from root to this section.
    E.g. ['# Title', '## Section 3', '### 3.1 Subsection']
    """
    headings: List[str] = []
    curr: Optional[Section] = section
    while curr is not None:
        if curr.level > 0 and curr.raw_heading:
            headings.append(curr.raw_heading)
        curr = curr.parent

    headings.reverse()
    if len(headings) > max_depth:
        # Preserve primary title and the most specific ancestor headings
        return [headings[0]] + headings[-(max_depth - 1):]
    return headings


def get_heading_context_str(section: Section, max_depth: int = 4) -> str:
    """
    Returns the formatted Markdown breadcrumb string for a section.
    E.g.:
        # Annual Report

        ## Financial Performance

        ### Revenue
    """
    crumbs = get_heading_breadcrumbs(section, max_depth=max_depth)
    return "\n\n".join(crumbs).strip()
