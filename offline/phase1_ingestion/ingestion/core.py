"""
Core implementation of the Document Ingestion module.

Converts documents into structure-preserving Markdown suitable for downstream
RAG chunking, embedding, and retrieval pipelines.
"""

import time
from os import PathLike
from pathlib import Path
from os import PathLike
from pathlib import Path
from typing import Optional, Union

from .code_tables import enrich_code_and_tables
from .config import IngestionConfig
from .diagrams import (
    extract_diagram_crops,
    get_gemini_client,
    replace_image_placeholders,
    summarize_diagram_crop,
)
from .exceptions import (
    DocumentNotFoundError,
    DocumentProcessingError,
    EmptyDocumentError,
    UnsupportedDocumentError,
)
from .formulas import enrich_formula_items
from .normalizer import normalize_markdown

# Module-level cache for default converter instance to avoid expensive re-initialization
_DEFAULT_CONVERTER: Optional[object] = None
_DEFAULT_CONFIG = IngestionConfig()


def _create_converter(config: IngestionConfig):
    """
    Creates and configures a Docling DocumentConverter instance according to config
    and hardware capabilities.
    """
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pdf_options = PdfPipelineOptions()
    pdf_options.do_ocr = config.enable_ocr
    pdf_options.do_table_structure = config.enable_table_structure
    pdf_options.do_formula_enrichment = config.enable_formula_enrichment
    pdf_options.do_code_enrichment = config.enable_code_enrichment
    pdf_options.do_picture_classification = config.enable_picture_classification

    # Hardware resource limits for laptop CPU execution
    if hasattr(pdf_options, "accelerator_options") and pdf_options.accelerator_options is not None:
        pdf_options.accelerator_options.num_threads = config.num_threads

    if hasattr(pdf_options, "table_structure_options") and pdf_options.table_structure_options is not None:
        pdf_options.table_structure_options.do_cell_matching = config.table_cell_matching
        if getattr(config, "table_mode", "fast").lower() == "fast":
            pdf_options.table_structure_options.mode = TableFormerMode.FAST
        else:
            pdf_options.table_structure_options.mode = TableFormerMode.ACCURATE

    format_options = {
        InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
    }

    return DocumentConverter(format_options=format_options)


def get_converter(config: Optional[IngestionConfig] = None):
    """
    Returns a configured DocumentConverter instance, reusing the cached default when applicable.
    """
    global _DEFAULT_CONVERTER

    if config is None or config == _DEFAULT_CONFIG:
        if _DEFAULT_CONVERTER is None:
            _DEFAULT_CONVERTER = _create_converter(_DEFAULT_CONFIG)
        return _DEFAULT_CONVERTER

    return _create_converter(config)


def inject_page_anchors(
    markdown: str,
    start_page: int = 1,
    anchor_format: str = "<!-- page: {page_no} -->",
    placeholder: str = "<!-- PAGE_BREAK -->",
) -> str:
    """
    Injects persistent page boundary anchor comments (e.g. <!-- page: 1 -->)
    at the start of each page for downstream Phase 2 chunk metadata attachment.
    """
    if not markdown:
        return markdown

    parts = markdown.split(placeholder)
    if len(parts) == 1:
        first_anchor = anchor_format.format(page_no=start_page)
        return f"{first_anchor}\n\n{markdown.strip()}\n"

    numbered_parts = [f"{anchor_format.format(page_no=start_page)}\n\n{parts[0].strip()}"]
    for i, part in enumerate(parts[1:], start=start_page + 1):
        anchor = anchor_format.format(page_no=i)
        numbered_parts.append(f"{anchor}\n\n{part.strip()}")

    return "\n\n".join(numbered_parts) + "\n"


def _enrich_document_structures(
    doc,
    path: Path,
    config: IngestionConfig,
    gemini_client: Optional[object] = None,
) -> None:
    """
    Enriches and post-processes DoclingDocument elements before markdown serialization:
    - Restores LaTeX mathematics via Gemini Vision bounding boxes with deterministic regex fallback.
    - Recovers source code newlines and indentation from PDF layout via PyMuPDF.
    - Formats tabular probability calculation outputs into standard Markdown tables (| q | z | P |).
    - Preserves multi-line table cell breaks using <br> tags to prevent cell flattening.
    """
    try:
        from docling_core.types.doc import CodeItem, FormulaItem, TableItem

        suffix = path.suffix.lower()

        formula_items = []
        code_items = []

        for item, _ in doc.iterate_items():
            if isinstance(item, FormulaItem):
                formula_items.append(item)
            elif isinstance(item, CodeItem):
                code_items.append(item)
            elif isinstance(item, TableItem) and config.preserve_table_cell_newlines and item.data is not None:
                if hasattr(item.data, "table_cells") and item.data.table_cells:
                    for cell in item.data.table_cells:
                        if cell.text and "\n" in cell.text:
                            cell.text = cell.text.replace("\n", "<br>")
                if hasattr(item.data, "grid") and item.data.grid:
                    for row in item.data.grid:
                        for cell in row:
                            if hasattr(cell, "text") and cell.text and "\n" in cell.text:
                                cell.text = cell.text.replace("\n", "<br>")

        # 1. Hybrid Formula Enrichment (Vision crop transcription + Unicode/Regex fallback)
        if formula_items:
            enrich_formula_items(
                pdf_path=path,
                formula_items=formula_items,
                gemini_client=gemini_client,
                gemini_model=config.gemini_model,
                custom_prompt=config.formula_prompt,
                enable_vision=config.enable_formula_vision and (suffix == ".pdf"),
            )

        # 2. Code Layout Recovery & Probability Tables
        if code_items:
            enrich_code_and_tables(
                pdf_path=path,
                code_items=code_items,
                enable_layout_recovery=config.enable_code_layout_recovery and (suffix == ".pdf"),
                enable_probability_tables=config.enable_probability_tables,
            )

    except Exception:
        # Non-fatal enrichment fallback
        pass


def ingestion(
    file_path: Union[str, PathLike],
    config: Optional[IngestionConfig] = None,
    image_output_dir: Optional[Union[str, PathLike]] = None,
) -> str:
    """
    Accepts a document file path and returns its content as clean, structure-preserving Markdown.

    This function represents Day 1 of the modular RAG pipeline:
    Document -> Markdown

    Supported formats: PDF (native, scanned, report, table-heavy), PPTX, DOCX, XLSX, HTML,
    markdown, and image formats.

    Args:
        file_path: Path to the document to be ingested.
        config: Optional IngestionConfig to customize OCR, table extraction, or normalization.
        image_output_dir: Directory where extracted diagram images should be saved.
                         Defaults to './images' in current working directory.

    Returns:
        Extracted content as a high-quality Markdown string.

    Raises:
        DocumentNotFoundError: If the file does not exist or is a directory.
        UnsupportedDocumentError: If the document format is not supported.
        DocumentProcessingError: If parsing or extraction fails.
        EmptyDocumentError: If the file is 0 bytes or yields no textual content.
    """
    cfg = config or _DEFAULT_CONFIG

    # 1. Validate file path
    path = Path(file_path).resolve()

    if not path.exists():
        raise DocumentNotFoundError(f"Document file not found: {path}")

    if path.is_dir():
        raise DocumentNotFoundError(f"Expected a file path, but received a directory: {path}")

    # 2. Check for empty file
    try:
        file_size = path.stat().st_size
    except OSError as e:
        raise DocumentProcessingError(f"Could not inspect file '{path}': {e}") from e

    if file_size == 0:
        raise EmptyDocumentError(f"Document file is empty (0 bytes): {path}")

    # 3. Validate format / extension
    suffix = path.suffix.lower()
    if suffix not in cfg.supported_extensions:
        raise UnsupportedDocumentError(
            f"Unsupported document format '{suffix}' for file: {path}. "
            f"Supported extensions are: {', '.join(sorted(cfg.supported_extensions))}"
        )

    # 4. Perform conversion using Docling
    from docling.datamodel.base_models import ConversionStatus
    from docling.exceptions import ConversionError

    converter = get_converter(cfg)

    try:
        conversion_result = converter.convert(str(path))
    except ConversionError as e:
        err_msg = str(e)
        if "not allowed" in err_msg.lower() or "not match any allowed format" in err_msg.lower():
            raise UnsupportedDocumentError(f"Format not supported by parser: {path} - {err_msg}") from e
        raise DocumentProcessingError(f"Docling conversion failed for '{path}': {err_msg}") from e
    except Exception as e:
        raise DocumentProcessingError(f"Unexpected error processing document '{path}': {e}") from e

    # 5. Check conversion status
    if conversion_result.status == ConversionStatus.FAILURE:
        error_details = (
            "; ".join(str(err) for err in conversion_result.errors)
            if conversion_result.errors
            else "Unknown extraction failure"
        )
        raise DocumentProcessingError(f"Docling conversion failed for '{path}': {error_details}")

    if conversion_result.document is None:
        raise DocumentProcessingError(f"Document conversion produced no document object for '{path}'.")

    # 6. Initialize shared Gemini client if API key is available
    gemini_client = get_gemini_client(cfg.gemini_api_key) if (cfg.enable_diagram_enrichment or cfg.enable_formula_vision) else None

    # 7. Pre-export structural enrichment (formulas, code layout, probability tables, multi-line table cells)
    _enrich_document_structures(conversion_result.document, path, cfg, gemini_client=gemini_client)

    # 8. Export to Markdown (injecting page break markers if enabled)
    page_break_placeholder = "<!-- PAGE_BREAK -->" if cfg.enable_page_anchors else None
    try:
        raw_markdown = conversion_result.document.export_to_markdown(
            image_placeholder=cfg.image_placeholder,
            escape_html=False,
            include_picture_classification=cfg.enable_picture_classification,
            page_break_placeholder=page_break_placeholder,
        )
    except Exception:
        # Fallback without extra arguments if serializer parameters vary
        try:
            raw_markdown = conversion_result.document.export_to_markdown(
                image_placeholder=cfg.image_placeholder,
                page_break_placeholder=page_break_placeholder,
            )
        except Exception as e:
            raise DocumentProcessingError(f"Failed to export document to Markdown for '{path}': {e}") from e

    # 9. Inject sequential page anchors (<!-- page: 1 -->, <!-- page: 2 -->, ...)
    if cfg.enable_page_anchors:
        raw_markdown = inject_page_anchors(
            raw_markdown,
            start_page=1,
            anchor_format=cfg.page_anchor_format,
            placeholder="<!-- PAGE_BREAK -->",
        )

    # 10. Enrich diagram images locally using PyMuPDF and Gemini Flash Vision
    if cfg.enable_diagram_enrichment and suffix == ".pdf":
        try:
            from docling_core.types.doc import PictureItem

            picture_items = [
                item for item, _ in conversion_result.document.iterate_items()
                if isinstance(item, PictureItem)
            ]
            if picture_items:
                if image_output_dir is not None:
                    target_image_dir = Path(image_output_dir) / cfg.diagram_image_dir
                else:
                    target_image_dir = Path.cwd() / cfg.diagram_image_dir

                crops = extract_diagram_crops(
                    pdf_path=path,
                    picture_items=picture_items,
                    output_image_dir=target_image_dir,
                    image_dir_name=cfg.diagram_image_dir,
                    dpi=cfg.diagram_dpi,
                )

                if crops:
                    enrichments = []
                    for idx, crop in enumerate(crops):
                        if idx > 0:
                            time.sleep(1.0)
                        enrichment = summarize_diagram_crop(
                            crop=crop,
                            client=gemini_client,
                            model_name=cfg.gemini_model,
                            custom_prompt=cfg.diagram_prompt,
                        )
                        enrichments.append(enrichment)

                    raw_markdown = replace_image_placeholders(
                        markdown=raw_markdown,
                        enrichments=enrichments,
                        placeholder=cfg.image_placeholder,
                    )
        except Exception:
            # Diagram enrichment failures are non-fatal; preserve extracted text
            pass

    # 11. Normalize Markdown
    if cfg.normalize_markdown:
        markdown_output = normalize_markdown(
            raw_markdown,
            max_consecutive_blank_lines=cfg.max_consecutive_blank_lines,
            unescape_html=cfg.unescape_html_entities,
            collapse_justified_spaces=cfg.collapse_justified_spaces,
            preserve_image_placeholders=True,
            dehyphenate=cfg.enable_dehyphenation,
            normalize_lists=cfg.enable_list_normalization,
            normalize_definitions=cfg.enable_variable_definition_normalization,
            normalize_inline_math_vars=cfg.enable_inline_math_normalization,
            eliminate_punctuation_spaces=cfg.enable_punctuation_spacing_cleanup,
            normalize_hierarchy=cfg.enable_hierarchy_normalization,
            format_metadata=cfg.enable_metadata_formatting,
            format_abstract_block=cfg.enable_abstract_formatting,
            protect_formula_italics=cfg.enable_formula_italic_protection,
            link_references=cfg.enable_reference_linking,
            bind_floating_titles=cfg.enable_floating_title_binding,
        )
    else:
        markdown_output = raw_markdown

    # 12. Check for empty extracted content
    if cfg.raise_on_empty and not markdown_output.strip():
        raise EmptyDocumentError(
            f"Document '{path}' was processed successfully but yielded no extractable textual content."
        )

    return markdown_output

