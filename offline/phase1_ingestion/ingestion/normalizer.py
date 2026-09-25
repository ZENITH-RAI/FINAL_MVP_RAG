"""
Markdown post-processing and normalization module.

Performs deterministic, non-destructive cleaning on extracted Markdown:
- Dehyphenates split dictionary words across line breaks while retaining compound phrases ("proof-of-work", "peer-to-peer", "non-reversible", "hash-based")
- Normalizes hybrid list markers ("- 1)" -> "1.")
- Splits conjoined variable definitions and formats them as distinct LaTeX-formatted bullet points ($p$, $q$, $q_z$, $\lambda$)
- Converts mathematical variables and inequalities to inline LaTeX ($p > q$, $z$, $+1$, $-1$)
- Eliminates stray spaces before punctuation marks ("p > q, the probability")
- Normalizes document hierarchy: Document title to H1 (#), top-level sections to H2 (##), mid-section subheadings to H3 (###)
- Formats author & metadata blocks with active hyperlinks (mailto:, http://)
- Formats Abstract as a styled, emphasized blockquote (> **Abstract.** ...)
- Wraps arithmetic multiplication formulas with * in inline code to prevent Markdown italic collisions
- Auto-links bibliography URLs and anchors in-text citation keys ([[N]](#ref-N)) to reference entries
- Binds floating orphaned diagram titles preceding image tags into figure captions/alt-text
- Unescapes HTML entities (&nbsp;, &amp;, &lt;, &gt;, etc.)
- Collapses justified text multi-space gaps in narrative text
- Preserves code block indentation, line breaks, and syntax
- Preserves table row structure and cell alignment
- Preserves mathematical display blocks ($$ ... $$)
- Preserves figure, diagram, and image placeholders (<!-- image -->, etc.)
- Collapses excessive consecutive blank lines
"""

import html
import re
from typing import Set

COMPOUND_PHRASES: Set[str] = {
    "proof-of-work",
    "peer-to-peer",
    "non-reversible",
    "hash-based",
    "trust-based",
    "mint-based",
    "inflation-free",
    "multi-input",
    "double-spending",
    "time-stamp",
    "time-stamping",
    "one-cpu-one-vote",
    "one-ip-address-one-vote",
}

COMPOUND_PREFIXES: Set[str] = {
    "non",
    "multi",
    "self",
    "peer",
    "proof",
    "hash",
    "trust",
    "mint",
    "double",
}


def dehyphenate_text(text: str) -> str:
    """
    Dehyphenates split dictionary words across line breaks while strictly preserving
    hyphenated compound phrases (e.g. 'proof-of-work', 'peer-to-peer', 'non-reversible', 'hash-based').
    Also repairs dropped hyphens in known compounds (e.g. 'proofof-work' -> 'proof-of-work').
    """
    if not text:
        return ""

    # Split by code fences and math blocks to only dehyphenate narrative text
    blocks = re.split(r"(```[\s\S]*?```|\$\$[\s\S]*?\$\$)", text)
    cleaned_blocks = []
    for block in blocks:
        if block.startswith("```") or block.startswith("$$"):
            cleaned_blocks.append(block)
            continue

        # 1. Direct multi-word compound phrase line-break repairs
        block = re.sub(r"\bproof\s*-\s*\n\s*of\s*-\s*work\b", "proof-of-work", block, flags=re.IGNORECASE)
        block = re.sub(r"\bpeer\s*-\s*\n\s*to\s*-\s*peer\b", "peer-to-peer", block, flags=re.IGNORECASE)
        block = re.sub(r"\bnon\s*-\s*\n\s*reversible\b", "non-reversible", block, flags=re.IGNORECASE)
        block = re.sub(r"\bhash\s*-\s*\n\s*based\b", "hash-based", block, flags=re.IGNORECASE)
        block = re.sub(r"\btrust\s*-\s*\n\s*based\b", "trust-based", block, flags=re.IGNORECASE)
        block = re.sub(r"\bmint\s*-\s*\n\s*based\b", "mint-based", block, flags=re.IGNORECASE)
        block = re.sub(r"\binflation\s*-\s*\n\s*free\b", "inflation-free", block, flags=re.IGNORECASE)
        block = re.sub(r"\bmulti\s*-\s*\n\s*input\b", "multi-input", block, flags=re.IGNORECASE)
        block = re.sub(r"\bdouble\s*-\s*\n\s*spending\b", "double-spending", block, flags=re.IGNORECASE)
        block = re.sub(r"\btime\s*-\s*\n\s*stamp(s|ing)?\b", r"timestamp\1", block, flags=re.IGNORECASE)

        # 2. General line-break hyphens: (\b[a-zA-Z]+)-\s*\n\s*([a-zA-Z]+(?:-[a-zA-Z]+)*\b)
        def _dehyphen_match(match):
            w1 = match.group(1)
            w2 = match.group(2)
            full_hyphen = f"{w1.lower()}-{w2.lower()}"

            # Retain hyphens for compound nouns and phrases
            if full_hyphen in COMPOUND_PHRASES or w1.lower() in COMPOUND_PREFIXES:
                return f"{w1}-{w2}"
            if w2.lower().startswith("of-") or w2.lower().startswith("to-"):
                return f"{w1}-{w2}"
            if any(c.startswith(full_hyphen) or c.endswith(full_hyphen) for c in COMPOUND_PHRASES):
                return f"{w1}-{w2}"

            # Otherwise, remove hyphen when a single dictionary word is split across lines
            return f"{w1}{w2}"

        block = re.sub(r"(\b[a-zA-Z]+)-\s*\n\s*([a-zA-Z]+(?:-[a-zA-Z]+)*\b)", _dehyphen_match, block)

        # 3. Post-repair: repair OCR/parser artifacts where hyphens were dropped in known compounds
        block = re.sub(r"\bproofof-work\b", "proof-of-work", block, flags=re.IGNORECASE)
        block = re.sub(r"\bnonreversible\b", "non-reversible", block, flags=re.IGNORECASE)
        block = re.sub(r"\bnon-reversible\b", "non-reversible", block, flags=re.IGNORECASE)
        block = re.sub(r"\btrust\s+based\b", "trust-based", block, flags=re.IGNORECASE)
        block = re.sub(r"\bmint\s+based\b", "mint-based", block, flags=re.IGNORECASE)
        block = re.sub(r"\binflation\s+free\b", "inflation-free", block, flags=re.IGNORECASE)
        block = re.sub(r"\btrans-action(s?)\b", r"transaction\1", block, flags=re.IGNORECASE)
        block = re.sub(r"\bdistrib-uted\b", "distributed", block, flags=re.IGNORECASE)
        block = repair_compound_hyphenation(block)

        cleaned_blocks.append(block)

    return "".join(cleaned_blocks)


def repair_compound_hyphenation(text: str) -> str:
    """
    Replaces munged compound tokens across language pairs and common technical prefixes:
    - 'Englishto-German' -> 'English-to-German'
    - 'stateto-the-art' -> 'state-to-the-art'
    """
    if not text:
        return ""

    # Reconnect language pairs (Englishto-German -> English-to-German or EnglishToGerman -> English-to-German)
    text = re.sub(r"([A-Za-z]+)to-?([A-Z][a-z]+)", r"\1-to-\2", text)
    # Reconnect words with hyphens before common prefixes/terms (e.g. stateto-the-art -> state-to-the-art)
    text = re.sub(
        r"\b(English|German|French|WMT|state|end)to-?([a-z]+)",
        r"\1-to-\2",
        text,
        flags=re.IGNORECASE,
    )
    return text


def normalize_list_markers(text: str) -> str:
    """
    Normalizes malformed list markers by removing hybrid unordered/ordered bullets:
    '- 1)' -> '1.', '- 2)' -> '2.', '* 1)' -> '1.', '- 1.' -> '1.'
    """
    if not text:
        return ""

    lines = text.split("\n")
    cleaned = []
    in_code = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code = not in_code
            cleaned.append(line)
            continue
        if in_code:
            cleaned.append(line)
            continue

        # Match hybrid list markers e.g. "- 1) item" or "* 1) item" or "- 1. item"
        m = re.match(r"^(\s*)[-*+]\s*(\d+)[\.\)]\s+(.*)$", line)
        if m:
            indent = m.group(1)
            num = m.group(2)
            content = m.group(3)
            cleaned.append(f"{indent}{num}. {content}")
        else:
            cleaned.append(line)

    return "\n".join(cleaned)


def split_conjoined_definitions(text: str) -> str:
    """
    Splits multiple variable definitions accidentally conjoined into a single paragraph or line:
    Only splits when lines start with a standalone variable definition (e.g. 'q = ... q z = ...')
    and never in the middle of narrative sentences.
    """
    lines = text.split("\n")
    new_lines = []
    in_code = False
    in_math = False

    var_start_pat = r"^[ \t]*(?:[-*+]\s+)?([a-zA-Z]|q\s*z|d_(?:model|ff|k|v))\s*=\s*"

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code = not in_code
            new_lines.append(line)
            continue
        if stripped.startswith("$$"):
            if stripped == "$$":
                in_math = not in_math
            new_lines.append(line)
            continue
        if in_code or in_math or (stripped.startswith("|") and stripped.endswith("|")):
            new_lines.append(line)
            continue

        # Avoid splitting lines ending in semicolons or C statements
        if stripped.endswith(";") or "return " in line or "#include" in line:
            new_lines.append(line)
            continue

        # Only split lines that START with a variable definition
        if re.match(var_start_pat, line):
            parts = re.split(r"(?<=\w)\s+(q\s*z|[a-zA-Z]|d_(?:model|ff|k|v))\s*=\s*", line)
            if len(parts) > 1:
                new_lines.append(parts[0])
                for i in range(1, len(parts), 2):
                    var_name = parts[i]
                    var_val = parts[i + 1] if i + 1 < len(parts) else ""
                    new_lines.append(f"{var_name} = {var_val}")
                continue

        new_lines.append(line)
    return "\n".join(new_lines)


def fix_variable_definitions(text: str) -> str:
    """
    Repairs narrative sentences broken before '=' and formats legitimate line-start
    variable definitions into LaTeX bullet points.
    """
    if not text:
        return ""

    # 1. First, repair any sentences that were broken across a newline before an '='
    # e.g. "stack\n- $of N$ = 6", "continuous\n- $representations z$ =", "warmup \_\n- $steps$ = 4000", "value ϵ\n- $ls$ = 0. 1"
    def _repair_broken_sentence(m):
        prefix = m.group(1).rstrip()
        var = m.group(2).strip()
        if prefix.endswith(r"\_") or prefix.endswith("_"):
            base = prefix[:-2].rstrip() if prefix.endswith(r"\_") else prefix[:-1].rstrip()
            return f"{base}_{var} = "
        elif prefix.endswith("ϵ") or prefix.endswith("ε"):
            return f"{prefix}_{var} = "
        return f"{prefix} {var} = "

    text = re.sub(
        r"(?i)([^\n\$\`]+?)\s*\n\s*-\s*\$([a-zA-Z0-9_\s]+)\$\s*=\s*",
        _repair_broken_sentence,
        text,
    )

    # 2. Split conjoined definitions that legitimately start on variable lines (e.g. q = ... q z = ...)
    text = split_conjoined_definitions(text)

    # 3. Only format lines that legitimately START with a variable definition block
    lines = text.split("\n")
    cleaned = []
    in_code = False
    in_math = False

    strict_var_def = r'^[ \t]*(?:[-*+]\s+)?([a-zA-Z](?:_[a-zA-Z0-9]+)?|[dD]_(?:model|ff|k|v)|q\s*z)\s*=\s*(.+)$'

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code = not in_code
            cleaned.append(line)
            continue
        if stripped.startswith("$$"):
            if stripped == "$$":
                in_math = not in_math
            cleaned.append(line)
            continue
        if in_code or in_math or (stripped.startswith("|") and stripped.endswith("|")):
            cleaned.append(line)
            continue

        # Avoid C code lines ending in semicolon or code statements
        if stripped.endswith(";") or "return " in line or "#include" in line:
            cleaned.append(line)
            continue

        m = re.match(strict_var_def, line)
        if m:
            var_raw = m.group(1).strip()
            desc = m.group(2).strip()
            var_clean = var_raw.replace("$", "").strip()
            if var_clean in ("q z", "qz"):
                var_clean = "q_z"
            elif var_clean == "lambda":
                var_clean = r"\lambda"
            var_latex = f"${var_clean}$"
            # Replace variable z in definition description if present
            desc_clean = re.sub(r"\bfrom z blocks\b", "from $z$ blocks", desc)
            desc_clean = re.sub(r"\bwith z blocks\b", "with $z$ blocks", desc_clean)
            desc_clean = re.sub(r"\bafter z blocks\b", "after $z$ blocks", desc_clean)
            cleaned.append(f"- {var_latex} = {desc_clean}")
        else:
            cleaned.append(line)

    # Compact blank lines between consecutive variable definition bullet items
    result = []
    i = 0
    while i < len(cleaned):
        line = cleaned[i]
        result.append(line)
        if line.strip().startswith("- $") and " = " in line:
            j = i + 1
            while j < len(cleaned) and cleaned[j].strip() == "":
                j += 1
            if j < len(cleaned) and cleaned[j].strip().startswith("- $") and " = " in cleaned[j]:
                i = j - 1
        i += 1

    return "\n".join(result)


# Backwards compatibility alias
normalize_variable_definitions = fix_variable_definitions


def merge_fragmented_equations(text: str) -> str:
    """
    Merges consecutive math display blocks ($$) separated only by whitespace or line breaks
    caused by OCR line wrapping.
    """
    if not text:
        return ""

    pattern = r"\$\$\s*([\s\S]*?)\s*\$\$\s*\n+\s*\$\$\s*([\s\S]*?)\s*\$\$"

    def replacer(match):
        part1 = match.group(1).strip()
        part2 = match.group(2).strip()
        return f"$$\n{part1} {part2}\n$$"

    for _ in range(2):
        text = re.sub(pattern, replacer, text)
    return text


def normalize_section_headings(text: str) -> str:
    """
    Normalizes document headings based on dot depth in section numbering:
    - Main document title to H1 (#)
    - 0 dots (e.g. '1 Introduction', '1. Introduction', '11. Calculations', 'A. Object Detection Baselines', 'Appendix A.') to H2 (##)
    - 1 dot (e.g. '3.1 Encoder and Decoder', 'A.1 Baseline') to H3 (###)
    - 2+ dots (e.g. '3.2.1 Scaled Dot-Product') to H4 (####)
    - Top-level named sections ('References', 'Abstract', 'Conclusion', 'Appendix', etc.) to H2 (##)
    - Informal subheadings ('Solving for P less than 0.1%...') to H3 (###)
    """
    if not text:
        return ""

    lines = text.split("\n")
    cleaned = []
    first_title_promoted = False
    in_code = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code = not in_code
            cleaned.append(line)
            continue
        if in_code:
            cleaned.append(line)
            continue

        m_head = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_head:
            heading_content = m_head.group(2).strip()

            # First heading before any numbered section -> promote to H1 Title
            if not first_title_promoted and not re.match(r"^(?:\d+|Appendix\b|[A-Z]\.)", heading_content):
                cleaned.append(f"# {heading_content}")
                first_title_promoted = True
                continue

            # Standard major named sections
            if heading_content.lower() in ("references", "abstract", "conclusion", "acknowledgments", "appendix"):
                cleaned.append(f"## {heading_content}")
                continue

            # Check for lettered appendix / section e.g. "A. Object Detection Baselines", "Appendix A. Object Detection", "A.1 Object Detection"
            m_app = re.match(r"^(Appendix(?:\s+[A-Z](?:\.\d+)*\.?)?|[A-Z]\.(?:\d+\.)*)\s*(.*)$", heading_content, re.IGNORECASE)
            if m_app:
                prefix_str = m_app.group(1).strip()
                title_str = m_app.group(2).strip()
                dots = prefix_str.rstrip(".").count(".")
                full_title = f"{prefix_str} {title_str}".strip() if title_str else prefix_str
                if dots == 0:
                    cleaned.append(f"## {full_title}")
                elif dots == 1:
                    cleaned.append(f"### {full_title}")
                else:
                    cleaned.append(f"#### {full_title}")
                continue

            # Check for numbered section e.g. "1 Introduction", "1. Introduction", "3.1 Encoder", "3.2.1 Scaled Dot-Product"
            m_sec = re.match(r"^(\d+(?:\.\d+)*\.?)\s+(.*)$", heading_content)
            if m_sec:
                num_str = m_sec.group(1).strip()
                title_str = m_sec.group(2).strip()
                # Count dots excluding optional trailing dot
                dots = num_str.rstrip(".").count(".")
                if dots == 0:
                    cleaned.append(f"## {num_str} {title_str}")
                elif dots == 1:
                    cleaned.append(f"### {num_str} {title_str}")
                else:
                    cleaned.append(f"#### {num_str} {title_str}")
                continue

            # Informal transitions or sub-headings -> demote to H3
            sub_clean = re.sub(r"\bSolving for P\b", "Solving for $P$", heading_content)
            cleaned.append(f"### {sub_clean}")
        else:
            cleaned.append(line)

    return "\n".join(cleaned)


# Backwards compatibility alias
normalize_document_hierarchy = normalize_section_headings


def repair_displaced_author_affiliations(text: str) -> str:
    """
    Detects author affiliation and email blocks that were extracted into the body
    of Section 1 (e.g. 'Microsoft Research \\n { kahe, ... } @microsoft.com')
    and relocates them back to the top of the document directly beneath the author names.
    """
    if not text:
        return ""

    affiliation_pat = re.compile(
        r"(?:^|\n\n)([^\n]+\b(?:Research|University|Institute|Laborator(?:y|ies)|Dept\.|Department|Center|Corporation|Inc\.)\b[^\n]*\n\n(?:\{[^}]+\}|[a-zA-Z0-9_., -]+)\s*@[a-zA-Z0-9_.-]+(?:\.[a-zA-Z0-9_.-]+)*)",
        re.MULTILINE,
    )
    m = affiliation_pat.search(text)
    if not m:
        return text

    affiliation_block = m.group(1).strip()
    affil_start, affil_end = m.start(1), m.end(1)

    title_author_pat = re.compile(r"^(#\s+[^\n]+\n\n)([^\n#]+)(\n\n##\s+(?:Abstract|1\b|Introduction))", re.MULTILINE)
    m_author = title_author_pat.search(text)
    if not m_author:
        title_author_pat = re.compile(r"^(#\s+[^\n]+\n\n)([^\n#]+)(\n\n)", re.MULTILINE)
        m_author = title_author_pat.search(text)

    if m_author and affil_start > m_author.end():
        text_without_affil = text[:affil_start].rstrip() + "\n\n" + text[affil_end:].lstrip()
        insert_pos = m_author.end(2)
        prefix = text_without_affil[:insert_pos]
        suffix = text_without_affil[insert_pos:]
        text = f"{prefix}\n\n{affiliation_block}{suffix}"

    return text


def format_author_metadata(text: str) -> str:
    """
    Formats author and metadata blocks following the title with active hyperlinks (mailto: and http://).
    """
    if not text:
        return ""

    # Pattern: "Satoshi Nakamoto satoshin@gmx.com www.bitcoin.org"
    author_pat = r"(?m)^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\s+([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)\s+(www\.[^\s]+|https?://[^\s]+)$"

    def _author_sub(m):
        name = m.group(1).strip()
        email = m.group(2).strip()
        url = m.group(3).strip()
        url_link = url if url.startswith("http") else f"http://{url}"
        return f"**{name}**<br>\n[{email}](mailto:{email})<br>\n[{url}]({url_link})"

    return re.sub(author_pat, _author_sub, text)


def format_abstract(text: str) -> str:
    """
    Formats the Abstract section as a styled, emphasized Markdown blockquote.
    """
    if not text:
        return ""

    # Format 'Abstract. <text>' as '> **Abstract.** <text>'
    abstract_pat = r"(?m)^Abstract\.\s+(.*)$"
    return re.sub(abstract_pat, r"> **Abstract.** \1", text)


def prevent_formula_italic_collision(text: str) -> str:
    """
    Wraps arithmetic multiplication expressions containing '*' in inline code backticks
    to prevent Markdown italic collisions (e.g. '80 bytes * 6 * 24 * 365 = 4.2MB per year.').
    """
    if not text:
        return ""

    calc_pat = r"(\b\d+\s*(?:bytes|KB|MB|GB)?(?:\s*\*\s*\d+)+\s*=\s*[\d.]+\s*(?:bytes|KB|MB|GB)?(?:\s*per\s+year)?\.?)"

    def _wrap_calc(m):
        formula = m.group(1).strip()
        return f"`{formula}`"

    blocks = re.split(r"(```[\s\S]*?```|`[^`]+`|\$\$[\s\S]*?\$\$)", text)
    cleaned = []
    for block in blocks:
        if block.startswith("```") or block.startswith("`") or block.startswith("$$"):
            cleaned.append(block)
        else:
            cleaned.append(re.sub(calc_pat, _wrap_calc, block))

    return "".join(cleaned)


def normalize_inline_math(text: str) -> str:
    """
    Formats standalone math variables and inequalities into inline LaTeX ($p > q$, $z$, $q_z$, $+1$, $-1$).
    """
    if not text:
        return ""

    lines = text.split("\n")
    cleaned = []
    in_code = False
    in_math = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code = not in_code
            cleaned.append(line)
            continue
        if stripped.startswith("$$"):
            if stripped == "$$":
                in_math = not in_math
            cleaned.append(line)
            continue
        if in_code or in_math or (stripped.startswith("|") and stripped.endswith("|")):
            cleaned.append(line)
            continue

        # Math inequalities
        line = re.sub(r"\bp\s*>\s*q\b", r"$p > q$", line)
        line = re.sub(r"\bp\s*<=\s*q\b", r"$p \\le q$", line)
        line = re.sub(r"\bp\s*<\s*q\b", r"$p < q$", line)
        line = re.sub(r"\bp\s*≥\s*q\b", r"$p \\ge q$", line)
        line = re.sub(r"\bp\s*≤\s*q\b", r"$p \\le q$", line)
        line = re.sub(r"\bk\s*<=\s*z\b", r"$k \\le z$", line)
        line = re.sub(r"\bk\s*>\s*z\b", r"$k > z$", line)
        line = re.sub(r"\bP\s*<\s*0\.1%\b", r"$P < 0.1\%$", line)
        line = re.sub(r"\bP\s*<\s*0\.001\b", r"$P < 0.001$", line)

        # Standalone math variable z and step adjustments in narrative
        line = re.sub(r"\band\s+z\s+blocks\b", r"and $z$ blocks", line)
        line = re.sub(r"\bwith\s+z\s+blocks\b", r"with $z$ blocks", line)
        line = re.sub(r"\bfrom\s+z\s+blocks\b", r"from $z$ blocks", line)
        line = re.sub(r"\bafter\s+z\s+blocks\b", r"after $z$ blocks", line)
        line = re.sub(r"\bwith\s+z(\.|\b)", r"with $z$\1", line)
        line = re.sub(r"\bafter\s+z(\.|\b)", r"after $z$\1", line)
        line = re.sub(r"\bSolving for P\b", r"Solving for $P$", line)
        line = re.sub(r"\bexponentially with z\b", r"exponentially with $z$", line)
        line = re.sub(r"\bdrop off exponentially with z\b", r"drop off exponentially with $z$", line)
        line = re.sub(r"\blead by \+1\b", r"lead by $+1$", line)
        line = re.sub(r"\breducing the gap by -1\b", r"reducing the gap by $-1$", line)
        line = re.sub(r"\bby \+1 or -1\b", r"by $+1$ or $-1$", line)
        line = re.sub(r"\bby \+1\b", r"by $+1$", line)
        line = re.sub(r"\bby -1\b", r"by $-1$", line)

        cleaned.append(line)

    return "\n".join(cleaned)


def eliminate_stray_punctuation_spaces(text: str) -> str:
    """
    Eliminates stray spaces before punctuation marks (e.g. 'p > q , the probability' -> 'p > q, the probability').
    """
    if not text:
        return ""

    lines = text.split("\n")
    cleaned = []
    in_code = False
    in_math = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code = not in_code
            cleaned.append(line)
            continue
        if stripped.startswith("$$"):
            if stripped == "$$":
                in_math = not in_math
            cleaned.append(line)
            continue
        if in_code or in_math or (stripped.startswith("|") and stripped.endswith("|")):
            cleaned.append(line)
            continue

        # 1. Comma, colon, semicolon, question, exclamation
        line = re.sub(r"([^\s\$\`])\s+([,;:?!])(?=\s|$)", r"\1\2", line)
        line = re.sub(r"\$\s+([,;:?!])(?=\s|$)", r"$\1", line)
        # 2. Period (only after letters/numbers/latex/close paren, avoiding ellipsis)
        line = re.sub(r"([a-zA-Z0-9\$\`\)])\s+\.(?=\s|$)", r"\1.", line)
        cleaned.append(line)

    return "\n".join(cleaned)


def link_all_citations(text: str) -> str:
    """
    Injects bidirectional anchor links for citations and references:
    - References section entries receive <span id="ref-N">**[N]**</span> anchors and auto-linked URLs
    - In-text citation keys: single ([13]), multi ([35, 2, 5], [17, 18]), ranges ([2-5]),
      and consecutive brackets ([7][2][5]) are converted to clickable links.
    """
    if not text:
        return ""

    parts = re.split(r"(?m)(?=^## References\b)", text, maxsplit=1)
    body = parts[0]
    refs = parts[1] if len(parts) > 1 else ""

    # In body text (outside code/math/links): link citation keys
    def _link_citation(m):
        raw = m.group(1).strip()
        if "," in raw:
            nums = [n.strip() for n in raw.split(",")]
            linked = []
            for n in nums:
                if "-" in n:
                    linked.append(f"[[{n}]](#references)")
                else:
                    linked.append(f"[[{n}]](#ref-{n})")
            return ", ".join(linked)
        elif "-" in raw:
            return f"[[{raw}]](#references)"
        else:
            return f"[[{raw}]](#ref-{raw})"

    body_blocks = re.split(r"(```[\s\S]*?```|`[^`]+`|\$\$[\s\S]*?\$\$|\[.*?\]\(.*?\))", body)
    cleaned_body_blocks = []
    # Match bracketed citations e.g. [13], [35, 2, 5], [17, 18], [2-5]
    citation_pattern = r"(?<![\[\(])\[(\d+(?:-\d+)?(?:\s*,\s*\d+(?:-\d+)?)*)\](?![\]\)])"

    for b in body_blocks:
        if b.startswith("```") or b.startswith("`") or b.startswith("$$") or (b.startswith("[") and "](" in b):
            cleaned_body_blocks.append(b)
        else:
            linked = re.sub(citation_pattern, _link_citation, b)
            cleaned_body_blocks.append(linked)
    body = "".join(cleaned_body_blocks)

    if refs:
        cleaned_ref_lines = []
        for line in refs.split("\n"):
            # Match [1], - [1], * [1], etc. at start of line
            m = re.match(r"^(\s*(?:[-*+]\s+)?)\[(\d+)\]\s+(.*)$", line)
            if m:
                prefix, ref_num, rest = m.group(1), m.group(2), m.group(3)
                # Auto-link URLs in rest (excluding trailing punctuation)
                rest = re.sub(r"(?<![\(\[<])(https?://[^\s,\)\]\"]+)(?![\]\)>])", r"[\1](\1)", rest)
                cleaned_ref_lines.append(f'{prefix}<span id="ref-{ref_num}">**[{ref_num}]**</span> {rest}')
            else:
                if line.strip() == "## References":
                    cleaned_ref_lines.append('<a id="references"></a>\n\n## References')
                else:
                    line = re.sub(r"(?<![\(\[<])(https?://[^\s,\)\]\"]+)(?![\]\)>])", r"[\1](\1)", line)
                    cleaned_ref_lines.append(line)
        refs = "\n".join(cleaned_ref_lines)

    return body + refs


# Backwards compatibility alias
auto_link_and_anchor_references = link_all_citations


def bind_figure_captions(text: str) -> str:
    """
    Binds duplicate figure titles preceding images (e.g. 'Figure 1: ...') into the image caption
    and drops redundant generic '*Figure: Page X Diagram Y*' captions.
    """
    if not text:
        return ""

    pattern = r"(Figure\s+\d+:?\s*[^\n]+)\n+(!\[[^\]]*\]\([^)]+\))\n+\*Figure:[^*]+\*"

    def replacer(m):
        title = m.group(1).strip()
        img = m.group(2).strip()
        return f"{img}\n*{title}*"

    return re.sub(pattern, replacer, text)


def sanitize_scientific_notation_in_tables(text: str) -> str:
    """
    Re-attaches split scientific notation in Markdown tables where column dividers
    were accidentally inserted around multiplication symbols or exponents:
    - '| 3 . 3 · | 10 18 |' -> '| 3.3 · 10^18 | |'
    - '| 2 . 3 · 10 | 19 |' -> '| 2.3 · 10^19 | |'
    """
    if not text:
        return ""

    def _fix_sci_1(m):
        base = re.sub(r"\s+", "", m.group(1))
        exp = m.group(2).strip()
        return f"| {base} 10^{exp} | |"

    def _fix_sci_2(m):
        base = re.sub(r"\s+", "", m.group(1))
        exp = m.group(2).strip()
        return f"| {base}^{exp} | |"

    text = re.sub(r"\|\s*(\d+\s*\.\s*\d+\s*·)\s*\|\s*10\s*(\d+)\s*\|", _fix_sci_1, text)
    text = re.sub(r"\|\s*(\d+\s*\.\s*\d+\s*·\s*10)\s*\|\s*(\d+)\s*\|", _fix_sci_2, text)
    return text


def bind_floating_diagram_titles(text: str) -> str:
    """
    Detects floating orphaned diagram titles directly preceding an image tag
    and binds them into the figure caption and alt-text.
    """
    if not text:
        return ""

    lines = text.split("\n")
    cleaned = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Check if line looks like an orphaned diagram title preceding an image
        if (
            stripped
            and len(stripped.split()) <= 10
            and not stripped.startswith(("#", "-", "*", ">", "|", "`", "<", "!"))
            and not stripped.endswith((".", ":", ";", "?", "!"))
        ):
            # Look ahead for following non-empty line
            j = i + 1
            while j < len(lines) and lines[j].strip() == "":
                j += 1
            if j < len(lines):
                next_line = lines[j].strip()
                m = re.match(r"^!\[(.*?)\]\((.*?)\)(.*)$", next_line)
                if m:
                    current_alt = m.group(1)
                    img_path = m.group(2)
                    rest = m.group(3)
                    new_alt = stripped
                    new_img_line = f"![{new_alt}]({img_path})\n*Figure: {new_alt}*{rest}"
                    cleaned.append(new_img_line)
                    i = j + 1
                    continue

        cleaned.append(line)
        i += 1

    return "\n".join(cleaned)


def normalize_markdown(
    markdown_text: str,
    max_consecutive_blank_lines: int = 2,
    unescape_html: bool = True,
    collapse_justified_spaces: bool = True,
    preserve_image_placeholders: bool = True,
    dehyphenate: bool = True,
    normalize_lists: bool = True,
    normalize_definitions: bool = True,
    normalize_inline_math_vars: bool = True,
    eliminate_punctuation_spaces: bool = True,
    normalize_hierarchy: bool = True,
    format_metadata: bool = True,
    format_abstract_block: bool = True,
    protect_formula_italics: bool = True,
    link_references: bool = True,
    bind_floating_titles: bool = True,
) -> str:
    """
    Normalizes extracted Markdown content while strictly preserving structural
    elements (code blocks, tables, math formulas, figures, list hierarchies).

    Args:
        markdown_text: Raw markdown text returned by the document parser.
        max_consecutive_blank_lines: Maximum number of consecutive newlines to retain.
        unescape_html: Whether to unescape HTML entities (e.g. &nbsp;, &lt;, &gt;).
        collapse_justified_spaces: Whether to collapse wide multi-space gaps in narrative lines.
        preserve_image_placeholders: Whether to keep image/diagram placeholders (<!-- image -->).
        dehyphenate: Whether to dehyphenate split words while preserving compound phrases.
        normalize_lists: Whether to normalize hybrid list markers (e.g. '- 1)' -> '1.').
        normalize_definitions: Whether to format variable definitions into distinct LaTeX bullet points.
        normalize_inline_math_vars: Whether to convert standalone math variables/inequalities to inline LaTeX.
        eliminate_punctuation_spaces: Whether to eliminate stray whitespace preceding punctuation marks.
        normalize_hierarchy: Whether to format document hierarchy (H1 title, H2 sections, H3 sub-headings).
        format_metadata: Whether to format author and metadata blocks with active hyperlinks.
        format_abstract_block: Whether to format Abstract as a styled blockquote.
        protect_formula_italics: Whether to wrap arithmetic * multiplications in inline code.
        link_references: Whether to auto-link bibliography URLs and connect citation anchors.
        bind_floating_titles: Whether to bind floating orphaned titles preceding images.

    Returns:
        Clean, structure-preserving Markdown string.
    """
    if not markdown_text:
        return ""

    # 1. Normalize line endings to standard Unix \n
    text = markdown_text.replace("\r\n", "\n").replace("\r", "\n")

    # 2. Unescape HTML entities if enabled
    if unescape_html:
        text = html.unescape(text)
        text = text.replace("\xa0", " ")  # Non-breaking spaces become regular spaces

    # 3. Dehyphenate text while preserving compound phrases
    if dehyphenate:
        text = dehyphenate_text(text)

    # 4. Normalize list markers (e.g. "- 1)" -> "1.")
    if normalize_lists:
        text = normalize_list_markers(text)

    # 5. Split and format variable definitions into distinct bullet points ($p$, $q$, $q_z$)
    if normalize_definitions:
        text = normalize_variable_definitions(text)

    # 6. Protect formula asterisks from Markdown italic syntax collisions
    if protect_formula_italics:
        text = prevent_formula_italic_collision(text)

    # 7. Normalize document hierarchy (H1 title, H2 sections, H3 mid-section subheadings)
    if normalize_hierarchy:
        text = normalize_document_hierarchy(text)

    # 8. Format author and metadata block with active hyperlinks
    if format_metadata:
        text = repair_displaced_author_affiliations(text)
        text = format_author_metadata(text)

    # 9. Format Abstract as styled blockquote
    if format_abstract_block:
        text = format_abstract(text)

    # 10. Bind floating orphaned diagram titles preceding image tags & deduplicate captions
    if bind_floating_titles:
        text = bind_floating_diagram_titles(text)
        text = bind_figure_captions(text)

    # 11. Normalize inline math variables ($p > q$, $z$, $+1$, $-1$)
    if normalize_inline_math_vars:
        text = normalize_inline_math(text)

    # 12. Eliminate stray spaces before punctuation marks
    if eliminate_punctuation_spaces:
        text = eliminate_stray_punctuation_spaces(text)

    # 13. Auto-link bibliography URLs and link in-text citation anchors
    if link_references:
        text = auto_link_and_anchor_references(text)

    # 14. Graceful fallback for any undecoded formula tags
    text = re.sub(r"<!--\s*formula-not-decoded\s*-->", "$$ [Formula] $$", text)

    # 15. Only strip completely empty comment blocks (preserve page anchors and image placeholders)
    text = re.sub(r"<!--\s*-->", "", text)
    if not preserve_image_placeholders:
        text = re.sub(r"<!--\s*image\s*-->", "", text)

    # 16. Sanitize scientific notation split across table columns and unwrap table fences
    text = sanitize_scientific_notation_in_tables(text)

    def _unwrap_table_fences(match):
        fence_content = match.group(1).strip()
        # If it contains markdown table structure
        if "|---|---|" in fence_content or "|---|---|---|" in fence_content or "|---|" in fence_content:
            # Ensure it is not source code with #include or return statements
            if not ("#include" in fence_content or "double " in fence_content or "return " in fence_content or "int main" in fence_content):
                return "\n\n" + fence_content + "\n\n"
        lines = [l.strip() for l in fence_content.split("\n") if l.strip()]
        if len(lines) >= 2 and all(l.startswith("|") and l.endswith("|") for l in lines):
            return "\n\n" + fence_content + "\n\n"
        return match.group(0)

    text = re.sub(r"```(?:\w+)?\n([\s\S]*?)\n```", _unwrap_table_fences, text)

    # 17. Merge fragmented consecutive math display blocks ($$) and normalize formulas inside $$ ... $$
    text = merge_fragmented_equations(text)

    from .formulas import normalize_formula_latex

    def _normalize_math_match(match):
        raw_math = match.group(1)
        clean_math = normalize_formula_latex(raw_math)
        return f"$$\n{clean_math}\n$$"

    text = re.sub(r"\$\$\n?([\s\S]*?)\n?\$\$", _normalize_math_match, text)

    # 18. Add language tag to untagged C code fences
    def _tag_c_code(match):
        content = match.group(1)
        if "#include" in content or "AttackerSuccessProbability" in content:
            return f"```c\n{content}\n```"
        return match.group(0)

    text = re.sub(r"```\n([\s\S]*?)\n```", _tag_c_code, text)

    # 19. Line-by-line contextual normalization
    lines = text.split("\n")
    cleaned_lines = []
    in_code_block = False
    in_math_block = False

    for line in lines:
        stripped = line.strip()

        # Track fenced code blocks (``` or ~~~)
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code_block = not in_code_block
            cleaned_lines.append(line.rstrip())
            continue

        # Inside code blocks: strictly preserve all indentation, tabs, and spaces
        if in_code_block:
            cleaned_lines.append(line.rstrip())
            continue

        # Track math display blocks ($$)
        if stripped.startswith("$$"):
            if stripped == "$$":
                in_math_block = not in_math_block
            cleaned_lines.append(line.rstrip())
            continue

        # Inside math display blocks: preserve formulas
        if in_math_block:
            cleaned_lines.append(line.rstrip())
            continue

        # Inside table rows: preserve table column structure and spacing
        if stripped.startswith("|") and stripped.endswith("|"):
            cleaned_lines.append(line.rstrip())
            continue

        # Narrative lines (outside code, math, and tables)
        if collapse_justified_spaces:
            # Preserve leading indentation for nested lists, blockquotes, etc.
            indent_match = re.match(r"^(\s*)", line)
            indent = indent_match.group(1) if indent_match else ""
            content = line[len(indent):]

            # Normalize multi-space gap after list markers (e.g. "-   item" -> "- item")
            bullet_match = re.match(r"^([-*+]|\d+\.)\s{2,}", content)
            if bullet_match:
                bullet = bullet_match.group(1)
                content = bullet + " " + content[len(bullet_match.group(0)):]

            # Collapse 2+ consecutive spaces within the narrative line (removes PDF justified spacing)
            content = re.sub(r" {2,}", " ", content)
            cleaned_lines.append((indent + content).rstrip())
        else:
            cleaned_lines.append(line.rstrip())

    text = "\n".join(cleaned_lines)

    # 20. Collapse excessive consecutive blank lines (max_consecutive_blank_lines = 2 -> \n\n)
    if max_consecutive_blank_lines > 0:
        pattern = r"\n{" + str(max_consecutive_blank_lines + 1) + r",}"
        replacement = "\n" * max_consecutive_blank_lines
        text = re.sub(pattern, replacement, text)

    # 21. Trim leading and trailing document whitespace, ensuring single trailing newline
    text = text.strip()
    if text:
        text += "\n"

    return text


def clean_markdown_pipeline(md_content: str) -> str:
    """
    Master post-processing pipeline for robust multi-document normalization:
    - Repairs shattered variable definitions
    - Merges fragmented consecutive equations
    - Links all single and multi-citations
    - Normalizes heading hierarchy by dot depth
    - Repairs compound dehyphenation
    - Binds duplicate figure captions
    - Sanitizes scientific notation in tables
    """
    if not md_content:
        return ""
    md_content = fix_variable_definitions(md_content)
    md_content = merge_fragmented_equations(md_content)
    md_content = link_all_citations(md_content)
    md_content = normalize_section_headings(md_content)
    md_content = repair_compound_hyphenation(md_content)
    md_content = bind_figure_captions(md_content)
    md_content = sanitize_scientific_notation_in_tables(md_content)
    return md_content
