"""
Configuration models for the Document Ingestion module.
Includes hardware-aware defaults optimized for local CPU/laptop execution.
"""

import os
from dataclasses import dataclass, field
from typing import Optional, Set

from dotenv import load_dotenv
import psutil

load_dotenv()


def is_hardware_constrained() -> bool:
    """
    Detects if the current system lacks a CUDA GPU or has constrained available RAM (< 2.5 GB).
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return True
    except Exception:
        return True

    try:
        avail_ram_gb = psutil.virtual_memory().available / (1024**3)
        return avail_ram_gb < 2.5
    except Exception:
        return True


def get_optimal_thread_count() -> int:
    """
    Returns optimal CPU thread count (defaults to physical cores, capped at 4)
    to prevent thermal throttling and thread starvation on laptops.
    """
    try:
        physical = psutil.cpu_count(logical=False) or 2
        return max(1, min(4, physical))
    except Exception:
        return 2


# Formats supported by Docling out of the box
DEFAULT_SUPPORTED_EXTENSIONS: Set[str] = {
    # PDFs (text, scanned, table-heavy, reports)
    ".pdf",
    # Office documents
    ".pptx",
    ".ppt",
    ".docx",
    ".doc",
    ".xlsx",
    ".xls",
    ".csv",
    # OpenDocument formats
    ".odt",
    ".ods",
    ".odp",
    # Text and markup
    ".html",
    ".htm",
    ".xhtml",
    ".asciidoc",
    ".adoc",
    ".md",
    ".markdown",
    # Image formats (scanned docs, infographics)
    ".png",
    ".jpg",
    ".jpeg",
    ".tiff",
    ".tif",
    ".bmp",
    ".webp",
    # Specialized / XML / E-Book
    ".epub",
    ".xml",
}


@dataclass(frozen=True)
class IngestionConfig:
    """
    Configuration options for document ingestion and markdown conversion.
    
    Attributes:
        enable_ocr: Whether to run OCR for scanned/image-based documents.
        enable_table_structure: Whether to extract structured tables using TableFormer.
        table_cell_matching: Whether to run cell matching to preserve table relationships.
        table_mode: 'fast' for lightweight ONNX TableFormer (recommended for laptops/CPU) or 'accurate'.
        low_memory_mode: When True, uses fast structural fallbacks for formulas and code instead of
                         loading heavy 2GB+ VLM transformer models on CPU.
        enable_formula_enrichment: Whether to invoke the heavy VLM CodeFormula neural decoder (requires GPU/high RAM).
        enable_code_enrichment: Whether to invoke the heavy VLM CodeFormula decoder for code.
        enable_picture_classification: Whether to classify pictures/diagrams/flowcharts.
        preserve_table_cell_newlines: Whether to convert multi-line cell breaks into <br> tags.
        unescape_html_entities: Whether to unescape HTML entities (&nbsp;, &amp;, &lt;, etc.).
        collapse_justified_spaces: Whether to collapse justified text spacing gaps in narrative text.
        num_threads: Number of CPU worker threads for inference.
        image_placeholder: Placeholder token for images/diagrams in output Markdown.
        normalize_markdown: Whether to normalize whitespace, entities, and line breaks.
        max_consecutive_blank_lines: Maximum number of consecutive blank lines allowed.
        raise_on_empty: Whether to raise EmptyDocumentError if parsed content is empty.
        supported_extensions: Set of supported lowercase file extensions.
        enable_diagram_enrichment: Whether to extract diagram crops using PyMuPDF and summarize with Gemini Flash.
        gemini_api_key: Gemini API key (defaults to GEMINI_API_KEY environment variable).
        gemini_model: Gemini vision model identifier (defaults to GEMINI_MODEL env or 'gemini-3.5-flash').
        diagram_image_dir: Relative directory name where extracted diagram images are saved (e.g. 'images').
        diagram_dpi: Resolution DPI for PyMuPDF rendering crops.
        diagram_prompt: Prompt instruction sent to Gemini Vision for diagram summarization.
        enable_formula_vision: Whether to enrich formulas using hybrid Gemini Flash vision crops or regex normalization.
        formula_prompt: Prompt instruction sent to Gemini Vision for mathematical equation transcription.
        enable_code_layout_recovery: Whether to recover original code indentation and newlines using PyMuPDF bounding boxes.
        enable_probability_tables: Whether to convert probability outputs and key-value tables into Markdown tables.
        enable_page_anchors: Whether to inject <!-- page: N --> comments into Markdown for Phase 2 chunk metadata.
        page_anchor_format: Format template for page break markers.
    """
    enable_ocr: bool = True
    enable_table_structure: bool = True
    table_cell_matching: bool = True
    table_mode: str = "fast"
    low_memory_mode: bool = True
    enable_formula_enrichment: bool = False  # Keep False on CPU laptops; uses zero-RAM fallback
    enable_code_enrichment: bool = False     # Keep False on CPU laptops to avoid loading 2GB VLM
    enable_picture_classification: bool = False
    preserve_table_cell_newlines: bool = True
    unescape_html_entities: bool = True
    collapse_justified_spaces: bool = True
    num_threads: int = field(default_factory=get_optimal_thread_count)
    image_placeholder: str = "<!-- image -->"
    normalize_markdown: bool = True
    max_consecutive_blank_lines: int = 2
    raise_on_empty: bool = True
    supported_extensions: Set[str] = field(default_factory=lambda: set(DEFAULT_SUPPORTED_EXTENSIONS))
    # Diagram extraction & Gemini Vision enrichment
    enable_diagram_enrichment: bool = True
    gemini_api_key: Optional[str] = field(default_factory=lambda: os.getenv("GEMINI_API_KEY"))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3-flash-preview"))
    diagram_image_dir: str = "images"
    diagram_dpi: int = 150
    diagram_prompt: str = (
        "Summarize this diagram concisely for a RAG knowledge base. "
        "Describe key components, arrows, flows, and transcribe any visible labels."
    )
    # Hybrid Formula Enrichment (Vision + Regex normalization fallback)
    enable_formula_vision: bool = True
    formula_prompt: str = (
        "Transcribe this mathematical equation into standard LaTeX format. "
        "Output ONLY the raw LaTeX expression (e.g. \\lambda = z \\frac{q}{p}). "
        "Do not wrap in markdown backticks or include explanations."
    )
    # Code Layout Recovery & Probability Tables
    enable_code_layout_recovery: bool = True
    enable_probability_tables: bool = True
    # Page Anchors for Downstream Phase 2 Chunking
    enable_page_anchors: bool = True
    page_anchor_format: str = "<!-- page: {page_no} -->"
    # Strict Formatting & Normalization Guidelines
    enable_dehyphenation: bool = True
    enable_list_normalization: bool = True
    enable_variable_definition_normalization: bool = True
    enable_inline_math_normalization: bool = True
    enable_punctuation_spacing_cleanup: bool = True
    enable_hierarchy_normalization: bool = True
    enable_metadata_formatting: bool = True
    enable_abstract_formatting: bool = True
    enable_formula_italic_protection: bool = True
    enable_reference_linking: bool = True
    enable_floating_title_binding: bool = True

