"""
Core Semantic Markdown Chunker for Phase 2.

Transforms Ingestion Markdown into semantically coherent, retrieval-friendly,
hierarchically aware Markdown chunks (list[str]).
"""

import re
from typing import Callable, List, Optional

from .config import ChunkingConfig
from .sections import (
    Section,
    ends_with_terminal_punctuation,
    extract_atomic_blocks,
    get_heading_breadcrumbs,
    get_heading_context_str,
    parse_markdown_to_tree,
)
from .tables import is_markdown_table, split_table_by_rows
from .tokens import count_tokens


def attach_heading_context(content: str, breadcrumbs: List[str]) -> str:
    """
    Prepends heading breadcrumbs to content without duplicating any heading
    already present at the top of content.
    """
    content = content.strip()
    if not breadcrumbs:
        return content
    if not content:
        return "\n\n".join(breadcrumbs).strip()

    # Check if content already starts with the leaf heading
    leaf_heading = breadcrumbs[-1].strip()
    if content.startswith(leaf_heading):
        ancestor_crumbs = breadcrumbs[:-1]
        if ancestor_crumbs:
            return f"{chr(10) + chr(10).join(ancestor_crumbs)}\n\n{content}".strip()
        return content

    return f"{chr(10) + chr(10).join(breadcrumbs)}\n\n{content}".strip()


def render_section_content(sec: Section) -> str:
    """Renders only the direct atomic content blocks of a section."""
    return "\n\n".join(b for b in sec.blocks if b.strip()).strip()


def render_section_subtree(sec: Section) -> str:
    """
    Recursively renders a section's heading, direct blocks, and all child subtrees.
    """
    parts: List[str] = []
    if sec.level > 0 and sec.raw_heading:
        parts.append(sec.raw_heading)

    content = render_section_content(sec)
    if content:
        parts.append(content)

    for child in sec.children:
        child_text = render_section_subtree(child)
        if child_text:
            parts.append(child_text)

    return "\n\n".join(parts).strip()


def split_paragraph_by_sentences(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    count_fn: Callable[[str], int],
) -> List[str]:
    """
    Splits an oversized narrative paragraph at natural sentence boundaries,
    applying overlap tokens across boundaries to prevent context loss.
    """
    text = text.strip()
    if not text:
        return []

    # Regex splits on whitespace following sentence-ending punctuation (.!?)
    sentence_end_regex = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
    raw_sentences = [s.strip() for s in sentence_end_regex.split(text) if s.strip()]
    if not raw_sentences:
        raw_sentences = [text]

    # If any individual sentence exceeds max_tokens, split by clauses or words
    expanded_sentences: List[str] = []
    for s in raw_sentences:
        if count_fn(s) <= max_tokens:
            expanded_sentences.append(s)
        else:
            # Split by clauses (, or ;)
            clause_regex = re.compile(r"(?<=[,;])\s+")
            clauses = [c.strip() for c in clause_regex.split(s) if c.strip()]
            for clause in clauses:
                if count_fn(clause) <= max_tokens:
                    expanded_sentences.append(clause)
                else:
                    # Split oversized clause by words
                    words = clause.split()
                    cur_words: List[str] = []
                    cur_tok = 0
                    for w in words:
                        w_tok = count_fn(w + " ")
                        if cur_words and (cur_tok + w_tok > max_tokens):
                            expanded_sentences.append(" ".join(cur_words))
                            cur_words = [w]
                            cur_tok = w_tok
                        else:
                            cur_words.append(w)
                            cur_tok += w_tok
                    if cur_words:
                        expanded_sentences.append(" ".join(cur_words))

    sentences = expanded_sentences
    chunks: List[str] = []
    cur_sentences: List[str] = []
    cur_tokens = 0

    i = 0
    while i < len(sentences):
        s = sentences[i]
        s_tokens = count_fn(s + " ")

        if cur_sentences and (cur_tokens + s_tokens > max_tokens):
            chunk_str = " ".join(cur_sentences).strip()
            chunks.append(chunk_str)

            # Calculate overlap sentences from end of cur_sentences
            if overlap_tokens > 0:
                overlap_sentences: List[str] = []
                overlap_tok = 0
                for prev_s in reversed(cur_sentences):
                    prev_tok = count_fn(prev_s + " ")
                    if overlap_tok + prev_tok <= overlap_tokens:
                        overlap_sentences.insert(0, prev_s)
                        overlap_tok += prev_tok
                    else:
                        break
                cur_sentences = overlap_sentences
                cur_tokens = overlap_tok
            else:
                cur_sentences = []
                cur_tokens = 0

            # Guard against getting stuck on overlap if single sentence exceeds remainder
            if cur_sentences and count_fn(" ".join(cur_sentences) + " " + s) > max_tokens:
                cur_sentences = []
                cur_tokens = 0
            continue
        else:
            cur_sentences.append(s)
            cur_tokens += s_tokens
            i += 1

    if cur_sentences:
        chunk_str = " ".join(cur_sentences).strip()
        if not (chunks and chunk_str == chunks[-1]):
            chunks.append(chunk_str)

    return chunks


def split_list_by_items(
    list_text: str,
    max_tokens: int,
    count_fn: Callable[[str], int],
) -> List[str]:
    """
    Splits an oversized Markdown list across item boundaries, keeping individual
    list items and their continuation lines intact.
    """
    lines = list_text.strip().split("\n")
    item_lines: List[List[str]] = []
    current_item: List[str] = []

    for line in lines:
        if re.match(r"^(\s*)([-*+]|\d+[\.\)])\s+", line):
            if current_item:
                item_lines.append(current_item)
            current_item = [line]
        else:
            if current_item:
                current_item.append(line)
            else:
                current_item = [line]
    if current_item:
        item_lines.append(current_item)

    items = ["\n".join(item) for item in item_lines]
    chunks: List[str] = []
    cur_items: List[str] = []
    cur_tokens = 0

    for itm in items:
        itm_tokens = count_fn(itm + "\n")
        if itm_tokens > max_tokens:
            # Item itself exceeds max_tokens; flush previous items first
            if cur_items:
                chunks.append("\n".join(cur_items).strip())
                cur_items = []
                cur_tokens = 0
            # Split the oversized item text
            sub_splits = split_paragraph_by_sentences(itm, max_tokens, 0, count_fn)
            chunks.extend(sub_splits)
            continue

        if cur_items and (cur_tokens + itm_tokens > max_tokens):
            chunks.append("\n".join(cur_items).strip())
            cur_items = [itm]
            cur_tokens = itm_tokens
        else:
            cur_items.append(itm)
            cur_tokens += itm_tokens

    if cur_items:
        chunks.append("\n".join(cur_items).strip())

    return chunks


def split_code_block(
    code_text: str,
    max_tokens: int,
    count_fn: Callable[[str], int],
) -> List[str]:
    """
    Splits an oversized fenced code block while ensuring opening and closing
    fence lines (e.g. ```python and ```) are preserved on every sub-chunk.
    """
    lines = code_text.strip().split("\n")
    if len(lines) <= 2:
        return [code_text.strip()]

    open_fence = lines[0]
    close_fence = lines[-1] if lines[-1].strip().startswith("`") or lines[-1].strip().startswith("~") else "```"
    code_body = lines[1:-1] if lines[-1].strip().startswith("`") or lines[-1].strip().startswith("~") else lines[1:]

    fence_overhead = count_fn(f"{open_fence}\n{close_fence}\n")
    budget = max(max_tokens - fence_overhead, 20)

    chunks: List[str] = []
    cur_lines: List[str] = []
    cur_tokens = 0

    for line in code_body:
        line_tokens = count_fn(line + "\n")
        if cur_lines and (cur_tokens + line_tokens > budget):
            sub_code = f"{open_fence}\n" + "\n".join(cur_lines) + f"\n{close_fence}"
            chunks.append(sub_code)
            cur_lines = [line]
            cur_tokens = line_tokens
        else:
            cur_lines.append(line)
            cur_tokens += line_tokens

    if cur_lines:
        sub_code = f"{open_fence}\n" + "\n".join(cur_lines) + f"\n{close_fence}"
        chunks.append(sub_code)

    return chunks


def split_atomic_block(
    block: str,
    max_tokens: int,
    overlap_tokens: int,
    count_fn: Callable[[str], int],
    headroom_tokens: int = 400,
) -> List[str]:
    """
    Dispatches an oversized atomic block to its appropriate structure-preserving
    splitter (table, list, code block, or sentence-based narrative).
    """
    if is_markdown_table(block):
        return split_table_by_rows(
            block,
            max_tokens,
            heading_context="",
            count_fn=count_fn,
            headroom_tokens=headroom_tokens,
        )

    stripped = block.strip()
    if (stripped.startswith("```") or stripped.startswith("~~~")) and "\n" in stripped:
        return split_code_block(block, max_tokens, count_fn=count_fn)

    if re.match(r"^(\s*)([-*+]|\d+[\.\)])\s+", stripped):
        return split_list_by_items(block, max_tokens, count_fn=count_fn)

    return split_paragraph_by_sentences(block, max_tokens, overlap_tokens, count_fn=count_fn)


def pack_blocks_into_chunks(
    blocks: List[str],
    breadcrumbs: List[str],
    config: ChunkingConfig,
    count_fn: Callable[[str], int],
) -> List[str]:
    """
    Packs a sequence of atomic blocks into retrieval-friendly Markdown chunks,
    attaching heading context, splitting oversized blocks, and merging
    microscopic units.
    """
    if not blocks:
        return []

    heading_ctx = (
        get_heading_context_str(
            Section(level=len(breadcrumbs), title="", raw_heading=breadcrumbs[-1] if breadcrumbs else ""),
            max_depth=config.max_heading_depth,
        )
        if (config.include_heading_context and breadcrumbs)
        else ""
    )
    # Calculate heading token overhead
    heading_overhead = count_fn(heading_ctx + "\n\n") if heading_ctx else 0
    content_budget = max(config.max_chunk_tokens - heading_overhead, 40)

    # 1. Expand blocks by splitting any individual block that exceeds content_budget
    normalized_units: List[str] = []
    for b in blocks:
        b_clean = b.strip()
        if not b_clean:
            continue
        if is_markdown_table(b_clean):
            table_limit = content_budget + config.table_headroom_tokens
            if count_fn(b_clean) <= table_limit:
                normalized_units.append(b_clean)
            else:
                sub_blocks = split_atomic_block(
                    b_clean,
                    max_tokens=content_budget,
                    overlap_tokens=config.overlap_tokens,
                    count_fn=count_fn,
                    headroom_tokens=config.table_headroom_tokens,
                )
                normalized_units.extend(sub_blocks)
        elif count_fn(b_clean) <= content_budget:
            normalized_units.append(b_clean)
        else:
            sub_blocks = split_atomic_block(
                b_clean,
                max_tokens=content_budget,
                overlap_tokens=config.overlap_tokens,
                count_fn=count_fn,
                headroom_tokens=config.table_headroom_tokens,
            )
            normalized_units.extend(sub_blocks)

    if not normalized_units:
        return []

    # 2. Greedily pack normalized units up to content_budget
    packed_chunks: List[str] = []
    cur_units: List[str] = []
    cur_tokens = 0

    def finalize_chunk(units: List[str]) -> None:
        if not units:
            return
        chunk_content = "\n\n".join(units).strip()
        final_chunk = attach_heading_context(chunk_content, breadcrumbs) if config.include_heading_context else chunk_content
        packed_chunks.append(final_chunk)

    idx = 0
    while idx < len(normalized_units):
        unit = normalized_units[idx]
        unit_tokens = count_fn(unit + "\n\n")

        # Case A: Tables are treated as standalone first-class blocks
        if is_markdown_table(unit):
            # Move any trailing page anchor from cur_units to the table unit
            pending_anchors = []
            while cur_units and re.match(r"^<!--\s*page:\s*\d+\s*-->$", cur_units[-1].strip()):
                dangling_anchor = cur_units.pop()
                cur_tokens -= count_fn(dangling_anchor + "\n\n")
                pending_anchors.insert(0, dangling_anchor)
            if pending_anchors:
                unit = f"{chr(10) + chr(10).join(pending_anchors)}\n\n{unit}"

            if cur_units:
                finalize_chunk(cur_units)
                cur_units = []
                cur_tokens = 0
            finalize_chunk([unit])
            idx += 1
            continue

        # Case B: Check if adding unit exceeds content_budget
        if cur_units and (cur_tokens + unit_tokens > content_budget):
            # B1. If cur_units ends with a standalone page anchor (<!-- page: N -->), move it to next chunk
            while cur_units and re.match(r"^<!--\s*page:\s*\d+\s*-->$", cur_units[-1].strip()):
                dangling_anchor = cur_units.pop()
                cur_tokens -= count_fn(dangling_anchor + "\n\n")
                unit = f"{dangling_anchor}\n\n{unit}"
                unit_tokens = count_fn(unit + "\n\n")

            # B2. Terminal punctuation check:
            # If cur_units does NOT end with terminal punctuation, check if unit completes it
            if cur_units and not ends_with_terminal_punctuation(cur_units[-1]):
                unit_clean = unit.strip()
                if unit_clean and (unit_clean[0].islower() or unit_clean.startswith(",") or unit_clean.startswith(";")):
                    cur_units.append(unit)
                    cur_tokens += unit_tokens
                    idx += 1
                    continue

            if cur_units:
                finalize_chunk(cur_units)
                cur_units = [unit]
                cur_tokens = unit_tokens
            else:
                cur_units = [unit]
                cur_tokens = unit_tokens
            idx += 1
            continue
        else:
            cur_units.append(unit)
            cur_tokens += unit_tokens
            idx += 1

    if cur_units:
        # Check if trailing page anchor left isolated
        while len(cur_units) > 1 and re.match(r"^<!--\s*page:\s*\d+\s*-->$", cur_units[-1].strip()):
            cur_units.pop()

        chunk_content = "\n\n".join(cur_units).strip()
        # Merge trailing tiny unit with previous chunk if it fits comfortably
        if (
            packed_chunks
            and not is_markdown_table(packed_chunks[-1])
            and not is_markdown_table(chunk_content)
            and cur_tokens < config.min_chunk_tokens
            and (count_fn(packed_chunks[-1] + "\n\n" + chunk_content) <= config.max_chunk_tokens)
        ):
            packed_chunks[-1] = f"{packed_chunks[-1]}\n\n{chunk_content}".strip()
        else:
            final_chunk = attach_heading_context(chunk_content, breadcrumbs) if config.include_heading_context else chunk_content
            packed_chunks.append(final_chunk)

    return packed_chunks


def process_section_node(
    sec: Section,
    config: ChunkingConfig,
    count_fn: Callable[[str], int],
) -> List[str]:
    """
    Recursively processes a Section node:
    - If the entire section subtree fits within max_chunk_tokens, it is emitted
      as a single coherent chunk.
    - If oversized, it breaks down into its direct blocks and child subsections,
      recursively packing each while maintaining heading context.
    - Merges adjacent tiny sibling subsections under their common parent.
    """
    crumbs = get_heading_breadcrumbs(sec, max_depth=config.max_heading_depth) if config.include_heading_context else []
    subtree_text = render_section_subtree(sec)
    if not subtree_text.strip():
        return []

    full_candidate = attach_heading_context(subtree_text, crumbs) if config.include_heading_context else subtree_text
    subtree_tokens = count_fn(full_candidate)

    # If entire subtree fits within max_chunk_tokens, emit as a single chunk!
    if sec.level > 0 and subtree_tokens <= config.max_chunk_tokens:
        return [full_candidate]

    # Section is oversized: process direct blocks first, then children
    chunks: List[str] = []

    # 1. Direct blocks of this section
    if sec.blocks:
        total_block_tokens = count_fn("\n\n".join(sec.blocks))
        if sec.children and total_block_tokens < config.min_chunk_tokens:
            # Section intro is small; prepend to first child so context flows naturally
            sec.children[0].blocks = sec.blocks + sec.children[0].blocks
        else:
            sec_block_crumbs = crumbs if crumbs else ([sec.raw_heading] if sec.raw_heading else [])
            block_chunks = pack_blocks_into_chunks(sec.blocks, sec_block_crumbs, config, count_fn)
            chunks.extend(block_chunks)

    # 2. Child subsections
    child_candidates: List[str] = []
    for child in sec.children:
        child_chunks = process_section_node(child, config, count_fn)
        for cc in child_chunks:
            child_candidates.append(cc)

    # 3. Merge adjacent micro-chunks from children if both are small and share parent
    i = 0
    while i < len(child_candidates):
        cand = child_candidates[i]
        cand_tokens = count_fn(cand)

        if cand_tokens < config.min_chunk_tokens and (i + 1 < len(child_candidates)):
            next_cand = child_candidates[i + 1]
            # Check if next candidate can be merged without exceeding max_chunk_tokens
            merged_text = f"{cand}\n\n{next_cand}".strip()
            if count_fn(merged_text) <= config.max_chunk_tokens:
                child_candidates[i + 1] = merged_text
                i += 1
                continue

        chunks.append(cand)
        i += 1

    return chunks


def chunk(markdown: str, config: Optional[ChunkingConfig] = None) -> List[str]:
    """
    Public Phase 2 Entrypoint: Semantic Markdown Chunking.

    Splits input Markdown into high-quality, retrieval-friendly chunks that:
    - Preserve Markdown hierarchy and prepend heading breadcrumbs
    - Keep tables intact or split row-by-row with replicated headers
    - Keep lists intact where practical
    - Split narrative paragraphs at sentence boundaries with token overlap
    - Avoid micro-fragments and orphaned headings
    - Remain completely deterministic without LLM calls or metadata wrapping

    Args:
        markdown: The Markdown string generated by Day 1 Ingestion.
        config: Optional ChunkingConfig tuning parameters.

    Returns:
        List[str]: A list of clean Markdown chunk strings.
    """
    if not markdown or not markdown.strip():
        return []

    cfg = config or ChunkingConfig()

    def count_fn(text: str) -> int:
        return count_tokens(text, custom_counter=cfg.token_counter)

    # Fast path: if the entire document fits comfortably within max_chunk_tokens
    stripped_doc = markdown.strip()
    if count_fn(stripped_doc) <= cfg.max_chunk_tokens:
        return [stripped_doc]

    # Parse into AST Section Tree
    root = parse_markdown_to_tree(stripped_doc)

    chunks: List[str] = []

    # Handle any root-level content (before the first heading)
    if root.blocks:
        real_content_blocks = [
            b for b in root.blocks
            if not (b.strip().startswith("<!--") and b.strip().endswith("-->"))
        ]
        if root.children and (not real_content_blocks or count_fn("\n\n".join(root.blocks)) < cfg.min_chunk_tokens):
            root.children[0].blocks = root.blocks + root.children[0].blocks
        else:
            root_chunks = pack_blocks_into_chunks(root.blocks, [], cfg, count_fn)
            chunks.extend(root_chunks)

    # Process all top-level sections
    for child in root.children:
        section_chunks = process_section_node(child, cfg, count_fn)
        chunks.extend(section_chunks)

    # Final post-processing safeguard:
    # Filter out empty or whitespace-only chunks, and ensure no trailing blanks
    sanitized_chunks: List[str] = []
    for c in chunks:
        c_clean = c.strip()
        # Avoid microscopic chunks with no meaningful content (e.g. isolated heading without body)
        lines = [line.strip() for line in c_clean.split("\n") if line.strip()]
        if not lines:
            continue
        # Check if chunk consists only of heading markers without any text body
        non_heading_lines = [l for l in lines if not l.startswith("#")]
        if not non_heading_lines and len(lines) == 1 and len(lines[0].split()) <= 4:
            # Single orphaned heading line without content; skip
            continue
        sanitized_chunks.append(c_clean)

    return sanitized_chunks
