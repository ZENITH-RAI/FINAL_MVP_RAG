"""
Operator-facing Markdown report generator for offline document ingestion runs.
"""

from pathlib import Path
from ..schemas import IngestionRunRecord


def export_ingestion_markdown(record: IngestionRunRecord, output_path: Path) -> Path:
    """
    Generates a structured, comprehensive Markdown report of an offline ingestion run.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    status_badges = {
        "SUCCESS": "🟢 SUCCESS",
        "PARTIAL": "🟡 PARTIAL SUCCESS",
        "FAILED": "🔴 FAILED",
        "ROLLED_BACK": "🟠 ROLLED BACK",
    }
    status_str = status_badges.get(record.status, record.status)

    lines = [
        f"# Ingestion Run Report: {record.ingestion_run_id}",
        "",
        f"**Release Status**: **{status_str}**  ",
        f"**Tenant ID**: `{record.tenant_id}`  ",
        f"**Document ID**: `{record.doc_id}`  ",
        f"**Version ID**: `{record.version_id}`  ",
        f"**Source File**: `{record.original_filename}` ({record.file_size_bytes:,} bytes)  ",
        f"**SHA-256 Digest**: `{record.source_hash}`  ",
        f"**Start Time**: `{record.start_time}`  ",
        f"**End Time**: `{record.end_time}`  ",
        f"**Total Duration**: `{record.total_duration_ms:,.1f} ms`  ",
        f"**Git Revision**: `{record.git_revision}`",
        "",
        "---",
        "",
        "## Executive Summary",
        "",
        f"- **Final State**: `{record.status}`",
        f"- **Rollback Executed**: {'YES' if record.rollback_performed else 'NO'}",
        f"- **Idempotent Skip**: {'YES (already active)' if record.idempotent_skip else 'NO'}",
    ]

    if record.failure_reason:
        lines.append(f"- **Failure Reason**: ❌ `{record.failure_reason}` (Phase: `{record.failed_phase or 'unknown'}`)")

    lines.extend([
        "",
        "---",
        "",
        "## Phase-by-Phase Execution Summary",
        "",
        "| Phase | Duration (ms) | Input | Output | Retries | Warnings | Status |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])

    for p_key, p_stats in record.phases.items():
        p_name = p_stats.phase_name.replace("_", " ").title()
        lines.append(
            f"| **{p_name}** | {p_stats.duration_ms:,.1f} | {p_stats.input_count} | "
            f"{p_stats.output_count} | {p_stats.retries} | {len(p_stats.warnings)} | `{p_stats.status}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Detailed Metrics Breakdown",
        "",
        "### 1. Document Extraction & OCR Metrics",
        "",
    ])

    if record.pdf_metrics:
        pdf = record.pdf_metrics
        lines.extend([
            "| Metric | Measured Value |",
            "| :--- | :--- |",
            f"| **Total Page Count** | {pdf.page_count} |",
            f"| **Pages with Text** | {pdf.pages_with_text} |",
            f"| **Pages Requiring OCR** | {pdf.pages_requiring_ocr} |",
            f"| **OCR Failures** | {pdf.ocr_failures} |",
            f"| **Images Extracted** | {pdf.image_count} |",
            f"| **Tables Extracted** | {pdf.table_count} |",
            f"| **Table Extraction Failures** | {pdf.table_extraction_failures} |",
            f"| **Extracted Characters** | {pdf.extracted_characters:,} |",
            f"| **Estimated Tokens** | {pdf.extracted_tokens:,} |",
        ])
    else:
        lines.append("_Document extraction metrics: `NOT MEASURED` (Phase skipped or not applicable)_\n")

    lines.extend([
        "",
        "### 2. Chunking & Token Distribution",
        "",
    ])

    if record.chunk_metrics:
        chk = record.chunk_metrics
        lines.extend([
            "| Metric | Measured Value |",
            "| :--- | :--- |",
            f"| **Total Chunks** | {chk.total_chunks} |",
            f"| **Min Tokens** | {chk.min_tokens} |",
            f"| **Max Tokens** | {chk.max_tokens} |",
            f"| **Mean Tokens** | {chk.mean_tokens:.1f} |",
            f"| **p50 Tokens** | {chk.p50_tokens:.1f} |",
            f"| **p95 Tokens** | {chk.p95_tokens:.1f} |",
            f"| **Chunks Exceeding Limit** | {chk.chunks_exceeding_limit} |",
            f"| **Chunks Missing Provenance** | {chk.chunks_with_missing_provenance} |",
            f"| **Duplicate Chunk IDs** | {chk.duplicate_chunk_ids_count} |",
        ])
    else:
        lines.append("_Chunking metrics: `NOT MEASURED`_\n")

    lines.extend([
        "",
        "### 3. Dense Vector Embedding Metrics",
        "",
    ])

    if record.embedding_metrics:
        emb = record.embedding_metrics
        lines.extend([
            "| Metric | Measured Value |",
            "| :--- | :--- |",
            f"| **Requested Embeddings** | {emb.requested_count} |",
            f"| **Successful Embeddings** | {emb.successful_count} |",
            f"| **Failed Embeddings** | {emb.failed_count} |",
            f"| **Retried Embeddings** | {emb.retried_count} |",
            f"| **Skipped Embeddings** | {emb.skipped_count} |",
            f"| **Embedding Dimension** | {emb.embedding_dimension} |",
            f"| **Dimension Consistent** | {'YES' if emb.dimension_consistent else 'NO (MISMATCH)'} |",
        ])
    else:
        lines.append("_Embedding metrics: `NOT MEASURED`_\n")

    lines.extend([
        "",
        "### 4. Database Storage & Verification",
        "",
    ])

    if record.storage_metrics:
        stg = record.storage_metrics
        lines.extend([
            "| Metric | Measured Value |",
            "| :--- | :--- |",
            f"| **Rows Inserted** | {stg.rows_inserted} |",
            f"| **Rows Updated** | {stg.rows_updated} |",
            f"| **Rows Rejected** | {stg.rows_rejected} |",
            f"| **Rows Rolled Back** | {stg.rows_rolled_back} |",
            f"| **Verified Retrievable Chunks** | {stg.verify_retrievable_count} |",
        ])
    else:
        lines.append("_Storage metrics: `NOT MEASURED`_\n")

    lines.extend([
        "",
        "---",
        "",
        "## Deterministic Integrity Checks",
        "",
        "| Check Name | Status | Audit Finding |",
        "| :--- | :--- | :--- |",
    ])

    for check in record.integrity_checks:
        c_status = "✅ PASS" if check.passed else "❌ FAIL"
        c_label = check.check_name.replace("_", " ").title()
        lines.append(f"| **{c_label}** | {c_status} | {check.message} |")

    lines.extend([
        "",
        "---",
        "",
        "## Artifact Manifest & Storage Locations",
        "",
        "| Artifact Store | Path / URI |",
        "| :--- | :--- |",
    ])

    for store_name, path_str in record.artifact_locations.items():
        lines.append(f"| `{store_name}` | `{path_str}` |")

    lines.append("")
    content = "\n".join(lines)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    return output_path
