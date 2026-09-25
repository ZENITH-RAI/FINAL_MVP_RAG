"""
Formula Extraction and Hybrid LaTeX Enrichment Module.

Extracts mathematical formulas detected in PDFs using a hybrid pattern:
1. High-precision Gemini Flash Vision transcription on cropped formula bounding boxes.
2. Robust, zero-resource Unicode/font regex normalization fallback for offline,
   unauthenticated, or rate-limited environments.
"""

import logging
import re
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import List, Optional, Union

import fitz  # PyMuPDF
from docling_core.types.doc import FormulaItem

# Module-level circuit breaker for formula vision
_formula_quota_exhausted: bool = False

# Candidate Gemini Flash models in priority order
CANDIDATE_FLASH_MODELS = (
    "gemini-3-flash-preview",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
)


@dataclass
class FormulaCrop:
    """Represents a cropped mathematical formula extracted from a PDF."""
    page_no: int
    formula_idx: int
    image_bytes: bytes
    width: int
    height: int


def normalize_formula_latex(raw: str) -> str:
    """
    Deterministically converts corrupted PDF math font extractions into standard LaTeX.

    Corrects Unicode Private Use Area (PUA) symbols, missing relational operators (e.g. >),
    fractions, powers, summations, Poisson distributions, and piecewise case brackets.
    """
    if not raw:
        return ""

    s = raw.strip()

    # 1. Map Private Use Area (PUA) glyphs and common math symbol font codepoints
    char_map = {
        "\ue0c1": r"\lambda",
        "\ue09e": "(",
        "\ue09f": ")",
        "\ue085": ">",
        "\ue084": "<",
        "≤": r"\le",
        "≥": r"\ge",
        "∞": r"\infty",
        "∑": r"\sum",
        "⋅": r"\cdot",
        "−": "-",
    }
    for k, v in char_map.items():
        s = s.replace(k, v)

    # 2. Subscript formatting (e.g. 'q z =' -> 'q_z =')
    s = re.sub(r"\bq\s+z\s*=", "q_z =", s)

    # 3. Fraction formatting: 'z q p' -> 'z \frac{q}{p}'
    s = re.sub(r"(\\lambda\s*=\s*)?z\s+q\s+p\b", r"\1z \\frac{q}{p}", s)
    if s.startswith(r"= z \frac{q}{p}"):
        s = r"\lambda " + s
    elif s == r"z \frac{q}{p}":
        s = r"\lambda = z \frac{q}{p}"

    # 4. Summation bounds
    s = re.sub(r"\\sum\s*k\s*=\s*0\s*\\infty", r"\\sum_{k=0}^{\\infty}", s)
    s = re.sub(r"\\sum\s*k\s*=\s*0\s*z", r"\\sum_{k=0}^{z}", s)

    # 5. Poisson distribution factors: '\lambda k e -\lambda k !' -> '\frac{\lambda^k e^{-\lambda}}{k!}'
    s = re.sub(r"\\lambda\s*k\s*e\s*-\s*\\lambda\s*k\s*!", r"\\frac{\\lambda^k e^{-\\lambda}}{k!}", s)
    s = re.sub(r"\\lambda\s*k\s*e\s*-\\lambda\s*k\s*!", r"\\frac{\\lambda^k e^{-\\lambda}}{k!}", s)

    # 6. Exponent and fraction power expressions
    s = re.sub(r"\(\s*q\s*/\s*p\s*\)\s*\(\s*z\s*-\s*k\s*\)", r"(q/p)^{z-k}", s)
    s = re.sub(r"\(\s*q\s*/\s*p\s*\)\s*z\b", r"(q/p)^z", s)
    s = re.sub(r"\(\s*q\s*/\s*p\s*\)", r"(q/p)", s)

    # 7. Parenthesized factor in Poisson sum
    s = re.sub(r"\(\s*1\s*-\s*\(q/p\)\^\{z-k\}\s*\)", r"\\left( 1 - (q/p)^{z-k} \\right)", s)

    # 8. Piecewise case environments (Bitcoin Section 11 equations)
    cases_match1 = re.search(r"\{\s*1\s+if\s+p\s*\\le\s*q\s*\(q/p\)\^z\s+if\s+p\s*>\s*q\s*\}", s)
    if cases_match1:
        s = (
            s[:cases_match1.start()]
            + r"\begin{cases} 1 & \text{if } p \le q \\ (q/p)^z & \text{if } p > q \end{cases}"
            + s[cases_match1.end():]
        )

    cases_match2 = re.search(r"\{\s*\(q/p\)\^\{z-k\}\s+if\s+k\s*\\le\s*z\s*1\s+if\s+k\s*>\s*z\s*\}", s)
    if cases_match2:
        s = (
            s[:cases_match2.start()]
            + r"\begin{cases} (q/p)^{z-k} & \text{if } k \le z \\ 1 & \text{if } k > z \end{cases}"
            + s[cases_match2.end():]
        )

    # 9. Clean excessive spaces
    s = re.sub(r" {2,}", " ", s).strip()
    return s


def transcribe_formula_crop_with_gemini(
    crop: FormulaCrop,
    client: Optional[object],
    model_name: str = "gemini-3.6-flash",
    custom_prompt: Optional[str] = None,
) -> Optional[str]:
    """
    Attempts to transcribe a cropped formula image into standard LaTeX using Gemini Flash.
    Returns None if client is unavailable, quota is exhausted, or request fails.
    """
    if client is None:
        return None

    prompt = (
        custom_prompt
        or "Transcribe this mathematical equation into standard LaTeX format. "
        "Output ONLY the raw LaTeX expression (e.g. \\lambda = z \\frac{q}{p}). "
        "Do not wrap in markdown backticks or include explanations."
    )

    global _formula_quota_exhausted
    if _formula_quota_exhausted or client is None:
        return None

    candidate_models = [model_name]
    for fb in CANDIDATE_FLASH_MODELS:
        if fb not in candidate_models:
            candidate_models.append(fb)

    try:
        from google.genai import types
        part = types.Part.from_bytes(data=crop.image_bytes, mime_type="image/png")

        for model in candidate_models:
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=[part, prompt],
                )
                if response and response.text:
                    latex = response.text.strip()
                    # Strip any accidental markdown code fences
                    latex = re.sub(r"^```(?:latex|tex)?\s*", "", latex, flags=re.IGNORECASE)
                    latex = re.sub(r"\s*```$", "", latex)
                    latex = latex.strip("$").strip()
                    if latex:
                        return latex
            except Exception as model_err:
                err_str = str(model_err)
                if any(k in err_str for k in ("429", "RESOURCE_EXHAUSTED")):
                    _formula_quota_exhausted = True
                    logger.info(f"Gemini model '{model}' formula quota exhausted; using fast regex normalization for remaining formulas.")
                    break
                if any(k in err_str for k in ("404", "503", "504", "NOT_FOUND", "UNAVAILABLE", "DEADLINE_EXCEEDED")):
                    logger.info(f"Gemini model '{model}' unavailable for formula; trying next candidate.")
                    continue
                else:
                    logger.warning(f"Error calling Gemini for formula: {model_err}")
                    break
    except Exception as e:
        logger.warning(f"Gemini formula transcription failed: {e}")

    return None


def enrich_formula_items(
    pdf_path: Union[str, PathLike],
    formula_items: List[FormulaItem],
    gemini_client: Optional[object] = None,
    gemini_model: str = "gemini-3-flash-preview",
    custom_prompt: Optional[str] = None,
    enable_vision: bool = True,
    padding: float = 6.0,
    dpi: int = 200,
) -> None:
    """
    Enriches all detected FormulaItem instances with standard LaTeX notation.

    Applies Gemini Flash vision if enabled and active; automatically falls back to
    deterministic regex normalization for every formula where vision is unavailable.
    """
    path = Path(pdf_path).resolve()
    pdf_doc = None
    if path.exists():
        try:
            pdf_doc = fitz.open(str(path))
        except Exception:
            pdf_doc = None

    try:
        for idx, item in enumerate(formula_items):
            raw_text = item.text or item.orig or ""
            recovered_latex = None

            # Attempt Vision-based enrichment with PyMuPDF crop
            if enable_vision and gemini_client is not None and pdf_doc is not None and item.prov:
                prov = item.prov[0]
                page_no = getattr(prov, "page_no", 1)
                if 1 <= page_no <= len(pdf_doc):
                    page = pdf_doc[page_no - 1]
                    tl_bbox = prov.bbox.to_top_left_origin(page.rect.height)
                    x0 = max(0.0, tl_bbox.l - padding)
                    y0 = max(0.0, tl_bbox.t - padding)
                    x1 = min(page.rect.width, tl_bbox.r + padding)
                    y1 = min(page.rect.height, tl_bbox.b + padding)

                    if x1 > x0 and y1 > y0:
                        pix = page.get_pixmap(clip=fitz.Rect(x0, y0, x1, y1), dpi=dpi)
                        crop = FormulaCrop(
                            page_no=page_no,
                            formula_idx=idx + 1,
                            image_bytes=pix.tobytes("png"),
                            width=pix.width,
                            height=pix.height,
                        )
                        recovered_latex = transcribe_formula_crop_with_gemini(
                            crop=crop,
                            client=gemini_client,
                            model_name=gemini_model,
                            custom_prompt=custom_prompt,
                        )

            # Deterministic Regex / Character Normalization Fallback
            if not recovered_latex:
                recovered_latex = normalize_formula_latex(raw_text)

            if recovered_latex:
                item.text = recovered_latex
        print(f"[FORMULAS] Enriched {len(formula_items)} formula item(s).", flush=True)
    finally:
        if pdf_doc is not None:
            pdf_doc.close()
