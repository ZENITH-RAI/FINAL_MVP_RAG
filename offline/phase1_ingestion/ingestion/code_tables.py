"""
Code Layout Recovery and Probability Table Formatting Module.

Recovers true whitespace, newlines, and indentation for CodeItem blocks from PDF
geometry using PyMuPDF, and converts probability output text into structured
Markdown tables (| q | z | P |).
"""

import logging
import re
from os import PathLike
from pathlib import Path
from typing import List, Optional, Union

import fitz  # PyMuPDF
from docling_core.types.doc import CodeItem

logger = logging.getLogger(__name__)


def parse_probability_output_to_table(text: str) -> Optional[str]:
    """
    Detects probability calculation outputs (e.g. Bitcoin Section 11) and converts
    them into clean, standard Markdown tables. Returns None if the text does not
    match a probability table pattern.
    """
    if not text:
        return None

    # Normalize cases where line-breaks split key-value pairs (e.g. 'z=50\nP=0.0000006')
    normalized = re.sub(r"(z\s*=\s*\d+)\s*\n\s*(P\s*=\s*[\d.eE+-]+)", r"\1 \2", text)
    normalized = re.sub(r"(q\s*=\s*[\d.]+)\s*\n\s*(z\s*=\s*\d+)", r"\1 \2", normalized)

    # Pattern 1: q=... with z=... P=...
    if ("P=" in normalized or "P =" in normalized) and ("z=" in normalized or "z =" in normalized):
        rows = []
        current_q = ""
        for line in normalized.strip().split("\n"):
            line = line.strip()
            if not line:
                continue

            q_match = re.match(r"^q\s*=\s*([\d.]+)", line)
            if q_match:
                current_q = q_match.group(1)
                line_rest = line[q_match.end():].strip()
            else:
                line_rest = line

            zp_matches = re.findall(r"z\s*=\s*(\d+)\s+P\s*=\s*([\d.eE+-]+)", line_rest)
            for z_val, p_val in zp_matches:
                rows.append((current_q, z_val, p_val))

        if rows:
            # Group rows by parameter q to prevent table sampling step distortion
            import collections
            groups = collections.OrderedDict()
            for q_val, z_val, p_val in rows:
                if q_val not in groups:
                    groups[q_val] = []
                groups[q_val].append((z_val, p_val))

            tables = []
            for q_val, items in groups.items():
                z_ints = []
                for z_str, _ in items:
                    try:
                        z_ints.append(int(z_str))
                    except ValueError:
                        pass

                step_str = ""
                if len(z_ints) >= 2:
                    diff = z_ints[1] - z_ints[0]
                    step_str = f" (step size $\\Delta z = {diff}$)"

                table_lines = [
                    f"**Calculations for $q = {q_val}${step_str}:**\n",
                    "| q | z | P |",
                    "|---|---|---|",
                ]
                for z_val, p_val in items:
                    table_lines.append(f"| {q_val} | {z_val} | {p_val} |")
                tables.append("\n".join(table_lines))

            return "\n\n".join(tables)

    # Pattern 2: Target solving thresholds (e.g. 'P < 0.001' with q=... z=...)
    if ("q=" in normalized or "q =" in normalized) and ("z=" in normalized or "z =" in normalized):
        title = "P < 0.001" if ("P <" in normalized or "P<" in normalized) else "z"
        rows = []
        for line in normalized.strip().split("\n"):
            line = line.strip()
            if not line or line.startswith("P <") or line.startswith("P<"):
                continue

            qz_matches = re.findall(r"q\s*=\s*([\d.]+)\s+z\s*=\s*(\d+)", line)
            for q_val, z_val in qz_matches:
                rows.append((q_val, z_val))

        if rows:
            header_z = f"z ({title})" if title != "z" else "z"
            table_header = f"**Solving for ${title}$:**\n\n" if title != "z" else ""
            md_lines = [
                f"{table_header}| q | {header_z} |",
                "|---|---|",
            ]
            for q_val, z_val in rows:
                md_lines.append(f"| {q_val} | {z_val} |")
            return "\n".join(md_lines)

    return None


def recover_code_text_from_pdf(
    pdf_path: Union[str, PathLike],
    item: CodeItem,
    padding: float = 2.0,
) -> Optional[str]:
    """
    Extracts raw text directly from the PDF bounding box for a CodeItem using PyMuPDF,
    preserving exact indentation, spaces, and line breaks.
    """
    if not item.prov:
        return None

    prov = item.prov[0]
    path = Path(pdf_path).resolve()
    if not path.exists():
        return None

    try:
        with fitz.open(str(path)) as pdf_doc:
            page_no = getattr(prov, "page_no", 1)
            if page_no < 1 or page_no > len(pdf_doc):
                return None

            page = pdf_doc[page_no - 1]
            tl_bbox = prov.bbox.to_top_left_origin(page.rect.height)
            clip = fitz.Rect(
                max(0.0, tl_bbox.l - padding),
                max(0.0, tl_bbox.t - padding),
                min(page.rect.width, tl_bbox.r + padding),
                min(page.rect.height, tl_bbox.b + padding),
            )
            raw_text = page.get_text("text", clip=clip)
            return raw_text.rstrip() if raw_text else None
    except Exception as e:
        logger.warning(f"Failed to recover code layout from PDF for page {prov.page_no}: {e}")
        return None


def enrich_code_and_tables(
    pdf_path: Union[str, PathLike],
    code_items: List[CodeItem],
    enable_layout_recovery: bool = True,
    enable_probability_tables: bool = True,
) -> None:
    """
    Enriches all CodeItem objects:
    - Restores indentation and newlines for source code.
    - Formats probability tables into clean Markdown tables.
    """
    for item in code_items:
        recovered = None
        if enable_layout_recovery:
            recovered = recover_code_text_from_pdf(pdf_path, item)

        content = recovered if recovered is not None else (item.text or "")

        # Check if this code item is actually a probability table
        if enable_probability_tables:
            table_md = parse_probability_output_to_table(content)
            if table_md:
                item.text = table_md
                continue

        # Otherwise retain layout-preserved source code
        if recovered:
            item.text = recovered
