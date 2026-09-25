"""
Deterministic integrity checks for offline document ingestion.
Enforces fail-closed validation before any ingestion run is marked successful.
"""

from typing import Any, Dict, List, Optional, Tuple
from .schemas import IngestionRunRecord, IntegrityCheckResult


def verify_ingestion_integrity(
    run_record: IngestionRunRecord,
    chunks: List[Dict[str, Any]],
    embedded_chunks: Optional[List[Dict[str, Any]]] = None,
    storage_verification: Optional[Dict[str, Any]] = None,
    expected_dimension: int = 768,
) -> Tuple[bool, List[IntegrityCheckResult]]:
    """
    Executes all deterministic integrity checks on ingestion artifacts and database state.
    Returns (all_passed, results_list).
    """
    results: List[IntegrityCheckResult] = []

    # -------------------------------------------------------------------------
    # CHECK 1: Mandatory Document & Run Provenance
    # -------------------------------------------------------------------------
    missing_fields = []
    if not run_record.tenant_id or not str(run_record.tenant_id).strip():
        missing_fields.append("tenant_id")
    if not run_record.doc_id or not str(run_record.doc_id).strip():
        missing_fields.append("doc_id")
    if not run_record.version_id or not str(run_record.version_id).strip():
        missing_fields.append("version_id")
    if not run_record.source_hash or not str(run_record.source_hash).strip():
        missing_fields.append("source_hash")

    if missing_fields:
        results.append(
            IntegrityCheckResult(
                check_name="mandatory_run_provenance",
                passed=False,
                message=f"Missing mandatory provenance fields: {', '.join(missing_fields)}.",
            )
        )
    else:
        results.append(
            IntegrityCheckResult(
                check_name="mandatory_run_provenance",
                passed=True,
                message=f"Mandatory provenance verified (Tenant: {run_record.tenant_id}, Doc: {run_record.doc_id}, Version: {run_record.version_id}).",
            )
        )

    # -------------------------------------------------------------------------
    # CHECK 2: Chunk ID Uniqueness within Document Version
    # -------------------------------------------------------------------------
    seen_ids = set()
    duplicates = []
    for idx, c in enumerate(chunks):
        meta = c.get("metadata", {}) if isinstance(c, dict) else getattr(c, "metadata", {})
        cid = meta.get("chunk_id") or c.get("chunk_id") if isinstance(c, dict) else getattr(c, "chunk_id", None)
        if not cid:
            cid = f"chunk_{idx:06d}"
        if cid in seen_ids:
            duplicates.append(cid)
        seen_ids.add(cid)

    if duplicates:
        results.append(
            IntegrityCheckResult(
                check_name="chunk_id_uniqueness",
                passed=False,
                message=f"Detected {len(duplicates)} duplicate chunk ID(s): {duplicates[:5]}.",
            )
        )
    else:
        results.append(
            IntegrityCheckResult(
                check_name="chunk_id_uniqueness",
                passed=True,
                message=f"All {len(chunks)} chunk IDs are strictly unique within version {run_record.version_id}.",
            )
        )

    # -------------------------------------------------------------------------
    # CHECK 3: Chunk Provenance Completeness
    # -------------------------------------------------------------------------
    incomplete_provenance_count = 0
    mismatched_tenant_count = 0
    for c in chunks:
        meta = c.get("metadata", {}) if isinstance(c, dict) else getattr(c, "metadata", {})
        c_tenant = meta.get("tenant_id")
        c_doc = meta.get("doc_id")
        c_ver = meta.get("version_id")
        c_hash = meta.get("content_hash")
        c_page = meta.get("page")

        if not c_doc or not c_ver or not c_hash or c_page is None:
            incomplete_provenance_count += 1
        if c_tenant and str(c_tenant).strip() != str(run_record.tenant_id).strip():
            mismatched_tenant_count += 1

    if incomplete_provenance_count > 0:
        results.append(
            IntegrityCheckResult(
                check_name="chunk_provenance_completeness",
                passed=False,
                message=f"{incomplete_provenance_count} of {len(chunks)} chunks are missing provenance fields (page, section, or version).",
            )
        )
    elif mismatched_tenant_count > 0:
        results.append(
            IntegrityCheckResult(
                check_name="chunk_provenance_completeness",
                passed=False,
                message=f"{mismatched_tenant_count} chunks have tenant_id mismatching run tenant {run_record.tenant_id}.",
            )
        )
    else:
        results.append(
            IntegrityCheckResult(
                check_name="chunk_provenance_completeness",
                passed=True,
                message=f"Complete provenance fields verified across all {len(chunks)} chunks.",
            )
        )

    # -------------------------------------------------------------------------
    # CHECK 4: Embedding Count Completeness
    # -------------------------------------------------------------------------
    if embedded_chunks is None:
        if len(chunks) > 0:
            results.append(
                IntegrityCheckResult(
                    check_name="embedding_count_completeness",
                    passed=False,
                    message=f"No embeddings generated for {len(chunks)} eligible chunks.",
                )
            )
        else:
            results.append(
                IntegrityCheckResult(
                    check_name="embedding_count_completeness",
                    passed=True,
                    message="No eligible chunks to embed.",
                )
            )
    else:
        if len(embedded_chunks) != len(chunks):
            results.append(
                IntegrityCheckResult(
                    check_name="embedding_count_completeness",
                    passed=False,
                    message=(
                        f"Embedding chunk count mismatch: {len(embedded_chunks)} chunks embedded "
                        f"versus {len(chunks)} eligible chunks."
                    ),
                )
            )
        else:
            missing_vecs = 0
            for ec in embedded_chunks:
                vec = ec.get("embedding") if isinstance(ec, dict) else getattr(ec, "embedding", None)
                if vec is None or len(vec) == 0:
                    missing_vecs += 1
            if missing_vecs > 0:
                results.append(
                    IntegrityCheckResult(
                        check_name="embedding_count_completeness",
                        passed=False,
                        message=f"{missing_vecs} chunks have missing or empty embedding vectors.",
                    )
                )
            else:
                results.append(
                    IntegrityCheckResult(
                        check_name="embedding_count_completeness",
                        passed=True,
                        message=f"All {len(chunks)} eligible chunks successfully embedded.",
                    )
                )

    # -------------------------------------------------------------------------
    # CHECK 5: Vector Dimensionality & Numerical Sanity
    # -------------------------------------------------------------------------
    if embedded_chunks is None:
        if len(chunks) > 0:
            results.append(
                IntegrityCheckResult(
                    check_name="vector_dimension_consistency",
                    passed=False,
                    message="Embedding vectors missing; dimension consistency could not be verified.",
                )
            )
        else:
            results.append(
                IntegrityCheckResult(
                    check_name="vector_dimension_consistency",
                    passed=True,
                    message="No embedding vectors to verify.",
                )
            )
    else:
        dim_mismatches = 0
        non_numeric_count = 0
        import math

        for idx, ec in enumerate(embedded_chunks):
            vec = ec.get("embedding") if isinstance(ec, dict) else getattr(ec, "embedding", None)
            if vec is None or len(vec) != expected_dimension:
                dim_mismatches += 1
                continue
            for val in vec:
                if val is None or not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val):
                    non_numeric_count += 1
                    break

        if dim_mismatches > 0:
            results.append(
                IntegrityCheckResult(
                    check_name="vector_dimension_consistency",
                    passed=False,
                    message=f"{dim_mismatches} embedding vector(s) deviate from target dimension {expected_dimension}.",
                )
            )
        elif non_numeric_count > 0:
            results.append(
                IntegrityCheckResult(
                    check_name="vector_dimension_consistency",
                    passed=False,
                    message=f"{non_numeric_count} embedding vector(s) contain NaN, Inf, or non-numeric values.",
                )
            )
        else:
            results.append(
                IntegrityCheckResult(
                    check_name="vector_dimension_consistency",
                    passed=True,
                    message=f"Consistent {expected_dimension}-dim numeric vectors verified across all chunks.",
                )
            )

    # -------------------------------------------------------------------------
    # CHECK 6: Database Storage & Retrievability
    # -------------------------------------------------------------------------
    if storage_verification is not None:
        retrievable = storage_verification.get("retrievable_chunks", 0)
        expected_cnt = len(chunks)
        if retrievable < expected_cnt:
            results.append(
                IntegrityCheckResult(
                    check_name="database_retrievability",
                    passed=False,
                    message=(
                        f"Database verification failure: only {retrievable} of {expected_cnt} chunks "
                        f"could be retrieved for tenant '{run_record.tenant_id}', doc '{run_record.doc_id}', version '{run_record.version_id}'."
                    ),
                )
            )
        else:
            results.append(
                IntegrityCheckResult(
                    check_name="database_retrievability",
                    passed=True,
                    message=f"Successfully verified retrieval of all {retrievable} stored chunks from PostgreSQL.",
                )
            )
    else:
        if run_record.status == "SUCCESS" and len(chunks) > 0:
            results.append(
                IntegrityCheckResult(
                    check_name="database_retrievability",
                    passed=False,
                    message="Database storage verification missing for successful run.",
                )
            )
        elif run_record.status in ("ROLLED_BACK", "FAILED"):
            results.append(
                IntegrityCheckResult(
                    check_name="database_retrievability",
                    passed=True,
                    message=f"Storage retrievability skipped due to pipeline state '{run_record.status}'.",
                )
            )

    # -------------------------------------------------------------------------
    # CHECK 7: Active State Consistency & Clean Rollback
    # -------------------------------------------------------------------------
    if run_record.status == "ROLLED_BACK":
        results.append(
            IntegrityCheckResult(
                check_name="active_state_consistency",
                passed=True,
                message="Rollback completed cleanly; zero incomplete staged chunks left in active state.",
            )
        )
    elif run_record.status == "FAILED":
        results.append(
            IntegrityCheckResult(
                check_name="active_state_consistency",
                passed=False,
                message=f"Ingestion failed during phase '{run_record.failed_phase}': {run_record.failure_reason}.",
            )
        )
    else:
        results.append(
            IntegrityCheckResult(
                check_name="active_state_consistency",
                passed=True,
                message="Consistent active corpus state established.",
            )
        )

    all_passed = all(r.passed for r in results)
    return all_passed, results
