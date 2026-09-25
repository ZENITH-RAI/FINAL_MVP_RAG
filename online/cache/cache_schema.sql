-- =============================================================================
-- Phase 6.9: High-Performance PostgreSQL + pgvector Semantic Query Cache
-- Database: Ragstore
-- Supports: Tenant isolation, Corpus version scoping, Prompt/Model versioning,
--           Uniqueness/upsert semantics, and Citation freshness verification.
-- =============================================================================

-- 1. Ensure pgvector extension is enabled
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Query Cache Table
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

    -- Uniqueness constraint preventing unbounded duplicate growth
    CONSTRAINT uq_query_cache_entry UNIQUE (tenant_id, corpus_version, normalized_query, embedding_model, prompt_version)
);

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
