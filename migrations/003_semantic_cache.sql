-- =============================================================================
-- Migration 003: Semantic Query Cache with Cosine HNSW Index
-- Description: Creates query_cache table with tenant isolation, corpus version
--              scoping, uniqueness constraints, and HNSW vector index.
-- =============================================================================

CREATE TABLE IF NOT EXISTS query_cache (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id VARCHAR(64) NOT NULL,
    corpus_version VARCHAR(64) NOT NULL DEFAULT 'initial',
    embedding_model VARCHAR(128) NOT NULL DEFAULT 'models/text-embedding-004',
    prompt_version VARCHAR(64) NOT NULL DEFAULT 'v1',
    retrieval_config_hash VARCHAR(64) NOT NULL DEFAULT 'default',
    query_text TEXT NOT NULL,
    normalized_query TEXT NOT NULL,
    query_embedding vector(768) NOT NULL,
    response_bundle JSONB NOT NULL,
    hit_count INTEGER NOT NULL DEFAULT 1,
    last_hit_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    expires_at TIMESTAMPTZ NOT NULL,

    CONSTRAINT uq_query_cache_entry UNIQUE (tenant_id, corpus_version, normalized_query, embedding_model, prompt_version)
);

-- Schema evolution for existing installations
ALTER TABLE query_cache ADD COLUMN IF NOT EXISTS corpus_version VARCHAR(64) NOT NULL DEFAULT 'initial';
ALTER TABLE query_cache ADD COLUMN IF NOT EXISTS embedding_model VARCHAR(128) NOT NULL DEFAULT 'models/text-embedding-004';
ALTER TABLE query_cache ADD COLUMN IF NOT EXISTS prompt_version VARCHAR(64) NOT NULL DEFAULT 'v1';
ALTER TABLE query_cache ADD COLUMN IF NOT EXISTS retrieval_config_hash VARCHAR(64) NOT NULL DEFAULT 'default';
ALTER TABLE query_cache ADD COLUMN IF NOT EXISTS normalized_query TEXT;
ALTER TABLE query_cache ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ;

-- Tier 1: Exact Normalized Query Lookup scoped to corpus version (Sub-2ms)
CREATE INDEX IF NOT EXISTS idx_query_cache_exact 
ON query_cache (tenant_id, corpus_version, normalized_query);

-- Tier 2: Vector Semantic Similarity Search (HNSW Cosine Operator)
CREATE INDEX IF NOT EXISTS idx_query_cache_embedding_hnsw
ON query_cache USING hnsw (query_embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- Tenant isolation, corpus version, and cleanup indexes
CREATE INDEX IF NOT EXISTS idx_query_cache_tenant_corpus 
ON query_cache (tenant_id, corpus_version);

CREATE INDEX IF NOT EXISTS idx_query_cache_expires 
ON query_cache (expires_at);
