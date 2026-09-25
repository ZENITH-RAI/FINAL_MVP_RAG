-- =============================================================================
-- Migration 001: Core Storage, Document Versioning, and Corpus Lifecycle
-- Description: Sets up vector extension, document_versions, tenant_corpus_state,
--              document_chunks table with HNSW and FTS indexes.
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Document Version Tracking Table
CREATE TABLE IF NOT EXISTS document_versions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id VARCHAR(64) NOT NULL,
    doc_id VARCHAR(128) NOT NULL,
    version_id VARCHAR(64) NOT NULL,
    content_hash VARCHAR(64) NOT NULL,
    source_filename VARCHAR(256) NOT NULL,
    ingestion_run_id VARCHAR(64) NOT NULL,
    parser_version VARCHAR(64) NOT NULL DEFAULT 'docling_pymupdf_v1.0',
    chunker_version VARCHAR(64) NOT NULL DEFAULT 'semantic_ast_v1.0',
    embedding_model VARCHAR(128) NOT NULL DEFAULT 'models/text-embedding-004',
    embedding_dimension INTEGER NOT NULL DEFAULT 768,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    state VARCHAR(32) NOT NULL DEFAULT 'staged', -- 'staged', 'active', 'superseded', 'failed'
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_tenant_doc_version UNIQUE (tenant_id, doc_id, version_id)
);

CREATE INDEX IF NOT EXISTS idx_doc_versions_lookup 
ON document_versions (tenant_id, doc_id, state);

CREATE INDEX IF NOT EXISTS idx_doc_versions_tenant_state 
ON document_versions (tenant_id, state);

-- 2. Tenant Corpus Global Fingerprint Table
CREATE TABLE IF NOT EXISTS tenant_corpus_state (
    tenant_id VARCHAR(64) PRIMARY KEY,
    corpus_version VARCHAR(64) NOT NULL,
    active_document_count INTEGER NOT NULL DEFAULT 0,
    total_chunks INTEGER NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 3. Chunks table with active state and versioning
CREATE TABLE IF NOT EXISTS document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id VARCHAR(64) NOT NULL,
    doc_id VARCHAR(128) NOT NULL,
    version_id VARCHAR(64) NOT NULL DEFAULT 'v1',
    chunk_id VARCHAR(128) NOT NULL,
    chunk_index INTEGER NOT NULL,
    total_chunks INTEGER,
    page INTEGER,
    section TEXT,
    content_type VARCHAR(32) DEFAULT 'text',
    text TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(768) NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_tenant_doc_version_chunk UNIQUE (tenant_id, doc_id, version_id, chunk_id)
);

-- Schema evolution for existing installations
ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS version_id VARCHAR(64) NOT NULL DEFAULT 'v1';
ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS is_active BOOLEAN NOT NULL DEFAULT TRUE;

-- 4. High-Performance HNSW Vector Index (Cosine Distance)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
ON document_chunks USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- 5. Multi-Tenant, Document, and Active Status Lookup Indexes
CREATE INDEX IF NOT EXISTS idx_chunks_tenant_id 
ON document_chunks (tenant_id);

CREATE INDEX IF NOT EXISTS idx_chunks_tenant_doc 
ON document_chunks (tenant_id, doc_id);

CREATE INDEX IF NOT EXISTS idx_chunks_tenant_active 
ON document_chunks (tenant_id, is_active);

CREATE INDEX IF NOT EXISTS idx_chunks_version_lookup 
ON document_chunks (tenant_id, doc_id, version_id);

CREATE INDEX IF NOT EXISTS idx_chunks_metadata_gin 
ON document_chunks USING gin (metadata);

-- 6. Full-Text Search Lexical Index (GIN on tsvector for Phase 8 Hybrid Retrieval)
CREATE INDEX IF NOT EXISTS idx_chunks_fts 
ON document_chunks USING gin (to_tsvector('english', text));
