-- =============================================================================
-- Migration 009: Durable Ingestion Jobs & Distributed Worker Coordination
-- Description: Creates ingestion_jobs table with tenant-isolation RLS,
--              progress tracking, worker heartbeats, and idempotency indexes.
-- =============================================================================

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id VARCHAR(64) NOT NULL UNIQUE,
    tenant_id VARCHAR(64) NOT NULL,
    doc_id VARCHAR(128) NOT NULL,
    version_id VARCHAR(64) NOT NULL,
    created_by VARCHAR(128) NOT NULL,
    idempotency_key VARCHAR(128),
    status VARCHAR(32) NOT NULL DEFAULT 'queued', -- 'queued', 'running', 'completed', 'failed', 'cancelled'
    stage VARCHAR(32) NOT NULL DEFAULT 'queued',  -- 'queued', 'parsing', 'chunking', 'normalizing', 'enriching', 'embedding', 'indexing', 'completed'
    progress_percent INTEGER NOT NULL DEFAULT 0,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    last_heartbeat_at TIMESTAMPTZ,
    locked_by VARCHAR(128),                       -- Worker instance identifier
    source_filename VARCHAR(256) NOT NULL,
    file_size_bytes BIGINT NOT NULL DEFAULT 0,
    content_hash VARCHAR(64),
    error_message TEXT,
    error_details JSONB NOT NULL DEFAULT '{}'::jsonb,
    metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMPTZ
);

-- Indexes for status lookups, tenant isolation, and worker polling
CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_tenant_status
ON ingestion_jobs (tenant_id, status);

CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_tenant_doc
ON ingestion_jobs (tenant_id, doc_id, version_id);

CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_idempotency
ON ingestion_jobs (tenant_id, idempotency_key)
WHERE idempotency_key IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_worker_claim
ON ingestion_jobs (status, created_at)
WHERE status = 'queued';

CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_heartbeat
ON ingestion_jobs (status, last_heartbeat_at)
WHERE status = 'running';

-- Enable and FORCE Row-Level Security
ALTER TABLE ingestion_jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE ingestion_jobs FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS rls_tenant_ingestion_jobs ON ingestion_jobs;

CREATE POLICY rls_tenant_ingestion_jobs ON ingestion_jobs
    FOR ALL
    USING (
        tenant_id = current_setting('app.current_tenant', true)
        OR current_setting('app.is_platform_admin', true) = 'true'
    )
    WITH CHECK (
        tenant_id = current_setting('app.current_tenant', true)
        OR current_setting('app.is_platform_admin', true) = 'true'
    );

-- Grant privileges to application runtime role
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_app_runtime') THEN
        GRANT SELECT, INSERT, UPDATE, DELETE ON ingestion_jobs TO rag_app_runtime;
    END IF;
END $$;
