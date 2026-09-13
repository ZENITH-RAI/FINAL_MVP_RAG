"""
Day 1: Document Ingestion Module
Converts unstructured/semi-structured documents to structure-preserving Markdown using Docling.
"""

from .code_tables import parse_probability_output_to_table
from .config import IngestionConfig
from .core import get_converter, ingestion, inject_page_anchors
from .diagrams import (
    DiagramCrop,
    DiagramEnrichment,
    extract_diagram_crops,
    replace_image_placeholders,
    summarize_diagram_crop,
)
from .exceptions import (
    DocumentNotFoundError,
    DocumentProcessingError,
    EmptyDocumentError,
    IngestionError,
    UnsupportedDocumentError,
)
from .formulas import normalize_formula_latex
from .normalizer import (
    auto_link_and_anchor_references,
    bind_figure_captions,
    bind_floating_diagram_titles,
    clean_markdown_pipeline,
    dehyphenate_text,
    eliminate_stray_punctuation_spaces,
    fix_variable_definitions,
    format_abstract,
    format_author_metadata,
    link_all_citations,
    merge_fragmented_equations,
    normalize_document_hierarchy,
    normalize_inline_math,
    normalize_list_markers,
    normalize_markdown,
    normalize_section_headings,
    normalize_variable_definitions,
    prevent_formula_italic_collision,
    repair_compound_hyphenation,
    sanitize_scientific_notation_in_tables,
)

__all__ = [
    "ingestion",
    "IngestionConfig",
    "get_converter",
    "inject_page_anchors",
    "normalize_formula_latex",
    "parse_probability_output_to_table",
    "normalize_markdown",
    "clean_markdown_pipeline",
    "dehyphenate_text",
    "repair_compound_hyphenation",
    "normalize_list_markers",
    "fix_variable_definitions",
    "normalize_variable_definitions",
    "normalize_inline_math",
    "eliminate_stray_punctuation_spaces",
    "normalize_section_headings",
    "normalize_document_hierarchy",
    "format_author_metadata",
    "format_abstract",
    "prevent_formula_italic_collision",
    "link_all_citations",
    "auto_link_and_anchor_references",
    "bind_figure_captions",
    "bind_floating_diagram_titles",
    "merge_fragmented_equations",
    "sanitize_scientific_notation_in_tables",
    "DiagramCrop",
    "DiagramEnrichment",
    "extract_diagram_crops",
    "summarize_diagram_crop",
    "replace_image_placeholders",
    "IngestionError",
    "DocumentNotFoundError",
    "UnsupportedDocumentError",
    "DocumentProcessingError",
    "EmptyDocumentError",
]
