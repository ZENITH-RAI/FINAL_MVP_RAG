-- =============================================================================
-- Day 5: Production-Grade PostgreSQL + pgvector Schema for Multi-Tenant RAG
-- Database: Ragstore
-- =============================================================================

-- 1. Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Create chunks table
CREATE TABLE IF NOT EXISTS document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id VARCHAR(64) NOT NULL,
    doc_id VARCHAR(128) NOT NULL,
    chunk_id VARCHAR(128) NOT NULL,
    chunk_index INTEGER NOT NULL,
    total_chunks INTEGER,
    page INTEGER,
    section TEXT,
    content_type VARCHAR(32) DEFAULT 'text',
    text TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(768) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    -- Idempotency constraint: identical chunk under tenant & doc cannot be duplicated
    CONSTRAINT uq_tenant_doc_chunk UNIQUE (tenant_id, doc_id, chunk_id)
);

-- 3. High-Performance HNSW Vector Index (Cosine Distance)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
ON document_chunks USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- 4. Multi-Tenant and Document Lookup Indexes
CREATE INDEX IF NOT EXISTS idx_chunks_tenant_id 
ON document_chunks (tenant_id);

CREATE INDEX IF NOT EXISTS idx_chunks_tenant_doc 
ON document_chunks (tenant_id, doc_id);

CREATE INDEX IF NOT EXISTS idx_chunks_metadata_gin 
ON document_chunks USING gin (metadata);

-- 5. Full-Text Search Lexical Index (GIN on tsvector for Phase 8 Hybrid Retrieval)
CREATE INDEX IF NOT EXISTS idx_chunks_fts 
ON document_chunks USING gin (to_tsvector('english', text));

