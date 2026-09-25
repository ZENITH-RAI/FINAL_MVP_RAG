"""
Diagram Extraction and Vision Enrichment Module.

Extracts diagram/figure bounding boxes locally during PDF ingestion using PyMuPDF (fitz)
in milliseconds with minimal memory (< 50 MB RAM). Sends cropped diagrams to Gemini Flash
for structured semantic understanding (components, flows, visible labels) and enriches
the output Markdown by replacing empty image placeholders.
"""

import collections
import logging
import re
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import fitz  # PyMuPDF
from docling_core.types.doc import PictureItem

logger = logging.getLogger(__name__)

# Module-level circuit breaker for diagram vision
_diagram_quota_exhausted: bool = False

# Primary fallback model list when specific Flash models are deprecated or under peak load
FALLBACK_FLASH_MODELS = (
    "gemini-3-flash-preview",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
)


@dataclass
class DiagramCrop:
    """Represents a cropped diagram image extracted locally from a PDF."""
    page_no: int
    fig_no: int
    rel_path: str
    abs_path: Path
    image_bytes: bytes
    width: int
    height: int


@dataclass
class DiagramEnrichment:
    """Represents the semantic summary and Markdown block for a diagram crop."""
    crop: DiagramCrop
    title: str
    summary: str
    markdown_block: str


def get_gemini_client(api_key: Optional[str] = None):
    """
    Initializes and returns a Google GenAI Client configured with safe HTTP timeouts
    and bounded retries to prevent indefinite blocking during rate spikes.
    """
    if not api_key:
        return None

    try:
        from google import genai
        from google.genai import types

        http_options = types.HttpOptions(
            timeout=8000,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        return genai.Client(api_key=api_key, http_options=http_options)
    except Exception as e:
        logger.warning(f"Failed to initialize Gemini client: {e}")
        return None


def extract_diagram_crops(
    pdf_path: Union[str, PathLike],
    picture_items: List[PictureItem],
    output_image_dir: Path,
    image_dir_name: str = "images",
    dpi: int = 150,
    padding: float = 4.0,
) -> List[DiagramCrop]:
    """
    Locally extracts diagram crops for all detected PictureItems using PyMuPDF (fitz).

    Runs in milliseconds and uses < 50 MB RAM. Operates on vector drawings, charts,
    and embedded raster images alike.

    Args:
        pdf_path: Path to the input PDF file.
        picture_items: Ordered list of PictureItem objects detected by Docling.
        output_image_dir: Target directory where image files will be saved.
        image_dir_name: Relative path name used in Markdown image links.
        dpi: Target resolution DPI for the extracted crop.
        padding: Small boundary padding (in PDF points) to prevent clipping lines.

    Returns:
        List of DiagramCrop instances corresponding to the picture items.
    """
    path = Path(pdf_path).resolve()
    if not path.exists():
        return []

    output_image_dir.mkdir(parents=True, exist_ok=True)
    crops: List[DiagramCrop] = []
    page_fig_counts: Dict[int, int] = collections.defaultdict(int)

    try:
        with fitz.open(str(path)) as pdf_doc:
            total_pages = len(pdf_doc)

            for item in picture_items:
                if not item.prov:
                    continue

                prov = item.prov[0]
                page_no = getattr(prov, "page_no", 1)

                if page_no < 1 or page_no > total_pages:
                    continue

                fitz_page = pdf_doc[page_no - 1]
                page_width = fitz_page.rect.width
                page_height = fitz_page.rect.height

                # Convert Docling bounding box (bottom-left origin) to PyMuPDF (top-left origin)
                bbox = prov.bbox
                tl_bbox = bbox.to_top_left_origin(page_height)

                # Add safety padding and clamp to page boundaries
                x0 = max(0.0, tl_bbox.l - padding)
                y0 = max(0.0, tl_bbox.t - padding)
                x1 = min(page_width, tl_bbox.r + padding)
                y1 = min(page_height, tl_bbox.b + padding)

                # Avoid rendering zero or negative area rectangles
                if x1 <= x0 or y1 <= y0:
                    continue

                clip_rect = fitz.Rect(x0, y0, x1, y1)

                # Render crop at crisp DPI using PyMuPDF C-engine
                pix = fitz_page.get_pixmap(clip=clip_rect, dpi=dpi)
                img_bytes = pix.tobytes("png")

                # Track figure index for this page (1-based)
                page_fig_counts[page_no] += 1
                fig_no = page_fig_counts[page_no]

                filename = f"page{page_no}_fig{fig_no}.png"
                img_abs_path = output_image_dir / filename
                img_abs_path.write_bytes(img_bytes)

                rel_path = f"{image_dir_name}/{filename}"

                crops.append(
                    DiagramCrop(
                        page_no=page_no,
                        fig_no=fig_no,
                        rel_path=rel_path,
                        abs_path=img_abs_path,
                        image_bytes=img_bytes,
                        width=pix.width,
                        height=pix.height,
                    )
                )

    except Exception as e:
        logger.error(f"Error extracting diagram crops from '{pdf_path}': {e}", exc_info=True)

    return crops


def _parse_gemini_response(response_text: str, default_title: str) -> Tuple[str, str]:
    """
    Parses Title and Summary fields from Gemini's structured response.
    """
    cleaned = response_text.strip()
    title = default_title
    summary = cleaned

    title_match = re.search(r"(?:^|\n)\s*Title\s*:\s*([^\n]+)", cleaned, re.IGNORECASE)
    summary_match = re.search(r"(?:^|\n)\s*Summary\s*:\s*([\s\S]+)$", cleaned, re.IGNORECASE)

    if title_match:
        extracted_title = title_match.group(1).strip()
        # Clean title of markdown asterisks or quotes
        extracted_title = extracted_title.strip("*_\"'").strip()
        if extracted_title:
            title = extracted_title

    if summary_match:
        summary = summary_match.group(1).strip()
    elif title_match:
        # Remove Title line from summary text if Summary header was omitted
        summary = cleaned[title_match.end():].strip()

    # Format summary into clean narrative paragraph(s)
    summary = summary.replace("\r\n", "\n").strip()

    return title, summary


def summarize_diagram_crop(
    crop: DiagramCrop,
    client: Optional[object],
    model_name: str = "gemini-3.5-flash",
    custom_prompt: Optional[str] = None,
) -> DiagramEnrichment:
    """
    Sends a diagram crop to Gemini Flash with a structured prompt and parses the result.

    Gracefully falls back if API key is not configured, quota is exhausted, or
    service is unavailable, ensuring zero pipeline interruption.
    """
    default_title = f"Page {crop.page_no} Diagram {crop.fig_no}"

    if client is None:
        title = default_title
        summary = f"Diagram extracted from page {crop.page_no}."
        block = f"![Figure: {title}]({crop.rel_path})\n> **Diagram Summary:** {summary}"
        return DiagramEnrichment(crop=crop, title=title, summary=summary, markdown_block=block)

    base_prompt = (
        custom_prompt
        or "Summarize this diagram concisely for a RAG knowledge base. "
        "Describe key components, arrows, flows, and transcribe any visible labels."
    )

    full_prompt = (
        f"{base_prompt}\n\n"
        "Provide your output in exactly this format:\n"
        "Title: <Concise descriptive figure title in 3-6 words>\n"
        "Summary: <Concise summary describing key components, flows, and visible labels>"
    )

    global _diagram_quota_exhausted
    if _diagram_quota_exhausted or client is None:
        title = default_title
        summary = f"Diagram extracted from page {crop.page_no}."
        block = f"![Figure: {title}]({crop.rel_path})\n> **Diagram Summary:** {summary}"
        print(f"[DIAGRAM] -> Fast fallback figure saved ({crop.rel_path})", flush=True)
        return DiagramEnrichment(crop=crop, title=title, summary=summary, markdown_block=block)

    candidate_models = [model_name]
    for fb in ("gemini-3-flash-preview", "gemini-flash-lite-latest", "gemini-3.5-flash-lite", "gemini-3.6-flash"):
        if fb not in candidate_models:
            candidate_models.append(fb)

    last_error: Optional[Exception] = None
    print(f"[DIAGRAM] Analyzing crop page {crop.page_no} fig {crop.fig_no} with Gemini Vision...", flush=True)

    try:
        from google.genai import types
        part = types.Part.from_bytes(data=crop.image_bytes, mime_type="image/png")

        for model in candidate_models:
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=[part, full_prompt],
                )
                if response and response.text:
                    title, summary = _parse_gemini_response(response.text, default_title)
                    summary_formatted = summary.replace("\n", " ").strip()
                    block = f"![Figure: {title}]({crop.rel_path})\n> **Diagram Summary:** {summary_formatted}"
                    print(f"[DIAGRAM] -> [Figure: {title}] ({crop.rel_path})", flush=True)
                    return DiagramEnrichment(crop=crop, title=title, summary=summary_formatted, markdown_block=block)
            except Exception as model_err:
                last_error = model_err
                err_str = str(model_err)
                if any(k in err_str for k in ("429", "RESOURCE_EXHAUSTED")):
                    _diagram_quota_exhausted = True
                    logger.info(f"Gemini model '{model}' quota exhausted; tripping circuit breaker for remaining diagrams.")
                    break
                if any(k in err_str for k in ("404", "503", "504", "NOT_FOUND", "UNAVAILABLE", "DEADLINE_EXCEEDED")):
                    logger.info(f"Gemini model '{model}' unavailable; trying next candidate.")
                    continue
                else:
                    logger.warning(f"Error calling Gemini model '{model}': {model_err}")
                    break

    except Exception as e:
        last_error = e
        logger.warning(f"Failed to generate diagram summary with Gemini: {e}")

    # Graceful fallback: preserve extracted image in markdown with clean fallback note
    error_note = f" (Summary unavailable: {type(last_error).__name__})" if last_error else ""
    title = default_title
    summary = f"Diagram extracted from page {crop.page_no}.{error_note}"
    block = f"![Figure: {title}]({crop.rel_path})\n> **Diagram Summary:** {summary}"
    print(f"[DIAGRAM] -> Fallback figure saved ({crop.rel_path})", flush=True)
    return DiagramEnrichment(crop=crop, title=title, summary=summary, markdown_block=block)


def replace_image_placeholders(
    markdown: str,
    enrichments: List[DiagramEnrichment],
    placeholder: str = "<!-- image -->",
) -> str:
    """
    Sequentially replaces `<!-- image -->` placeholders with corresponding
    diagram Markdown figure blocks and summaries, binding any floating diagram
    titles in the preceding text directly into the figure caption.

    Args:
        markdown: Raw or pre-normalized markdown containing image placeholders.
        enrichments: Ordered list of DiagramEnrichment instances.
        placeholder: The placeholder token to search and replace.

    Returns:
        Updated markdown with image tags replaced by rich figure summaries.
    """
    if not enrichments or not markdown:
        return markdown

    parts = markdown.split(placeholder)
    if len(parts) == 1:
        return markdown

    result_chunks = [parts[0]]
    for idx in range(1, len(parts)):
        enrichment_idx = idx - 1
        prev_chunk = result_chunks[-1]

        # Check if the text immediately preceding the image placeholder is a floating diagram title
        extracted_caption = None
        prev_lines = prev_chunk.rstrip().split("\n")
        if prev_lines:
            candidate_line = prev_lines[-1].strip()
            # If candidate is a concise title (1-10 words, not starting with # or - or *, no period at end)
            if (
                candidate_line
                and len(candidate_line.split()) <= 10
                and not candidate_line.startswith(("#", "-", "*", ">", "|", "`"))
                and not candidate_line.endswith((".", ":", ";", "?", "!"))
            ):
                extracted_caption = candidate_line
                # Remove the orphaned title line from the preceding text chunk
                prev_lines.pop()
                result_chunks[-1] = "\n".join(prev_lines).rstrip() + "\n\n"

        if enrichment_idx < len(enrichments):
            enrichment = enrichments[enrichment_idx]
            crop = enrichment.crop
            title = extracted_caption if extracted_caption else enrichment.title
            summary = enrichment.summary

            block = f"![{title}]({crop.rel_path})\n*Figure: {title}*\n> **Diagram Summary:** {summary}"
            result_chunks.append(f"\n\n{block}\n\n")
        else:
            result_chunks.append(placeholder)
        result_chunks.append(parts[idx])

    return "".join(result_chunks)
