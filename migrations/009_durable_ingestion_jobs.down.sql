-- =============================================================================
-- Migration 009 (Rollback): Drop Ingestion Jobs Table
-- =============================================================================

DROP POLICY IF EXISTS rls_tenant_ingestion_jobs ON ingestion_jobs;
DROP TABLE IF EXISTS ingestion_jobs CASCADE;
