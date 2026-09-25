-- =============================================================================
-- Migration 007: Tenant Corpus Lifecycle, Deletion, Retention, and Recovery
-- Description: Adds lifecycle timestamps, retention tracking, quarantine reasons
--              to document_versions, creates document_lifecycle_events with RLS.
-- =============================================================================

-- 1. Schema evolution on document_versions table
ALTER TABLE document_versions ADD COLUMN IF NOT EXISTS deleted_at TIMESTAMPTZ;
ALTER TABLE document_versions ADD COLUMN IF NOT EXISTS deleted_by VARCHAR(128);
ALTER TABLE document_versions ADD COLUMN IF NOT EXISTS retention_until TIMESTAMPTZ;
ALTER TABLE document_versions ADD COLUMN IF NOT EXISTS quarantined_at TIMESTAMPTZ;
ALTER TABLE document_versions ADD COLUMN IF NOT EXISTS quarantine_reason TEXT;
ALTER TABLE document_versions ADD COLUMN IF NOT EXISTS activated_at TIMESTAMPTZ;
ALTER TABLE document_versions ADD COLUMN IF NOT EXISTS deactivated_at TIMESTAMPTZ;

-- 2. Indexes for state lookups and retention purge scanning
CREATE INDEX IF NOT EXISTS idx_doc_versions_retention
ON document_versions (tenant_id, state, retention_until)
WHERE state = 'deleted';

CREATE INDEX IF NOT EXISTS idx_doc_versions_active_lookup
ON document_versions (tenant_id, doc_id, state)
WHERE state = 'active';

-- 3. Document Lifecycle Audit Events Table
CREATE TABLE IF NOT EXISTS document_lifecycle_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id VARCHAR(64) NOT NULL,
    doc_id VARCHAR(128) NOT NULL,
    version_id VARCHAR(64) NOT NULL,
    event_type VARCHAR(64) NOT NULL,
    from_state VARCHAR(32),
    to_state VARCHAR(32) NOT NULL,
    principal_id VARCHAR(128),
    reason TEXT,
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_lifecycle_events_tenant_doc
ON document_lifecycle_events (tenant_id, doc_id, created_at DESC);

-- 4. Enable Row-Level Security (RLS) on document_lifecycle_events
ALTER TABLE document_lifecycle_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE document_lifecycle_events FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS rls_tenant_lifecycle_events ON document_lifecycle_events;

CREATE POLICY rls_tenant_lifecycle_events ON document_lifecycle_events
    FOR ALL
    USING (
        tenant_id = current_setting('app.current_tenant', true)
        OR current_setting('app.is_platform_admin', true) = 'true'
    )
    WITH CHECK (
        tenant_id = current_setting('app.current_tenant', true)
        OR current_setting('app.is_platform_admin', true) = 'true'
    );
