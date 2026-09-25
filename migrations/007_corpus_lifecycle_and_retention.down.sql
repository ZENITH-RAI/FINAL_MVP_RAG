-- =============================================================================
-- Migration 007 Down: Rollback Corpus Lifecycle, Retention, and Events
-- =============================================================================

DROP POLICY IF EXISTS rls_tenant_lifecycle_events ON document_lifecycle_events;
DROP TABLE IF EXISTS document_lifecycle_events;
DROP INDEX IF EXISTS idx_doc_versions_retention;
DROP INDEX IF EXISTS idx_doc_versions_active_lookup;

ALTER TABLE document_versions DROP COLUMN IF EXISTS deleted_at;
ALTER TABLE document_versions DROP COLUMN IF EXISTS deleted_by;
ALTER TABLE document_versions DROP COLUMN IF EXISTS retention_until;
ALTER TABLE document_versions DROP COLUMN IF EXISTS quarantined_at;
ALTER TABLE document_versions DROP COLUMN IF EXISTS quarantine_reason;
ALTER TABLE document_versions DROP COLUMN IF EXISTS activated_at;
ALTER TABLE document_versions DROP COLUMN IF EXISTS deactivated_at;
