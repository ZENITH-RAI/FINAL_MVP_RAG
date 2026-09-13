<!-- page: 1 -->

# PHASE 1: DOCUMENT INGESTION & PARSING

Day 1 Architecture & Engineering Guide - Transforming Unstructured Documents into Structured Markdown

### Executive Summary: Phase 1 Mission

Phase 1 takes raw, unstructured documents (PDF, DOCX, Scanned Images) and converts them into pristine, hierarchically structured Markdown while strictly preserving reading order, multi-column layouts, tables, and physical page boundary markers. Everything downstream in RAG depends on the quality of this layer.

## 1. Why Ingestion Exists & Why Naive Extractors Destroy RAG

Most tutorials teach developers to extract PDF text using basic tools like pypdf or pdfminer. In production enterprise systems, this approach causes silent, catastrophic retrieval failures. Here is what happens when naive extractors process real-world documents:

| Naive Extraction Flaw      | What Actually Happens                                                         | Impact on Downstream RAG                                                                    |
|----------------------------|-------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| Multi-column Reading Order | Text is extracted left-to-right across columns, merging unrelated paragraphs. | Sentences from Column A blend into Column B, producing incomprehensible garbage embeddings. |
| Crushed Tables             | Table borders and cells are stripped into a single unformatted run of text.   | Numerical relationships between headers, rows, and cells are permanently destroyed.         |
| Lost Heading Hierarchy     | Headers look identical to regular text (just larger font).                    | Downstream chunkers cannot recognize topical boundaries or semantic sections.               |
| Lost Page Numbers          | Page boundaries vanish entirely during continuous string extraction.          | RAG LLM cannot cite 'According to Page 5, Table 2' - enterprise compliance fails.           |

## 2. Core Engine: Docling Layout Analysis

To solve these flaws, production RAG uses vision-based layout-aware parsing. We utilize Docling (backed by IBM Granite vision models) with PyMuPDF (fitz) as an ultra-fast fallback. Docling executes a computer vision pipeline:

- Bounding Box Detection: Identifies bounding regions for paragraphs, headers, tables, captions, and figures.
- Reading Order Graph: Connects multi-column text in true semantic reading order, regardless of spatial layout.
- Table Reconstruction: Converts pixel-level grid cells into syntactically valid Markdown tables.
- Page Boundary Injection: Automatically inserts <!-- page: N --> markers at every page break.

### Production Gotcha: The Universal Intermediate Representation

<!-- page: 2 -->

Why Markdown? Markdown is the gold-standard intermediate representation for RAG. Unlike JSON or HTML, Markdown uses minimal token overhead for LLMs, natively represents headers (#, ##), retains table syntax (|---|), and allows human visual inspection during debugging.

## 3. Architecture & Data Contracts

```
INPUT:  raw_pdf_path: Path ('stores/pdf_store/attention_is_all_you_need.pdf')
   ↓    [Phase 1 Ingestion Engine: Docling + PyMuPDF Fallback]
OUTPUT: structured_markdown: str ('stores/md_store/attention_is_all_you_need.md')
        Features: '', '# Heading 1', '| Table | Headers |'
```

## 4. Production Verification Checklist

- 4 Reading Order Test: Academic 2-column papers must not interleave text across columns.
- 4 Table Syntax Test: Every table must have matching pipes | and header separator |---|.
- 4 Page Marker Test: Grep for <!-- page: [[0-9]](#references)+ --> and verify total count matches PDF page count.
- 4 Zero OCR Hallucination: Mathematical symbols, formulas, and author emails must remain verbatim.
