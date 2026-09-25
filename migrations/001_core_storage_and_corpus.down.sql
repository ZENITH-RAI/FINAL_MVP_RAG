-- =============================================================================
-- Migration 001 Rollback: Drop core storage and corpus lifecycle tables
-- =============================================================================

DROP TABLE IF EXISTS document_chunks CASCADE;
DROP TABLE IF EXISTS tenant_corpus_state CASCADE;
DROP TABLE IF EXISTS document_versions CASCADE;
