-- =============================================================================
-- Migration 004: Conversational Sessions and Multi-Turn State
-- Description: Creates rag_conversation_sessions table with optimistic locking,
--              tenant/principal isolation, and TTL index.
-- =============================================================================

CREATE TABLE IF NOT EXISTS rag_conversation_sessions (
    session_id VARCHAR(64) PRIMARY KEY,
    tenant_id VARCHAR(64) NOT NULL,
    principal_id VARCHAR(128) NOT NULL,
    version INT NOT NULL DEFAULT 1,
    corpus_version VARCHAR(64) NOT NULL DEFAULT 'initial',
    is_stale BOOLEAN NOT NULL DEFAULT FALSE,
    messages JSONB NOT NULL DEFAULT '[]'::jsonb,
    summary TEXT,
    turn_count INT NOT NULL DEFAULT 0,
    total_tokens INT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    expires_at TIMESTAMPTZ NOT NULL
);

-- Efficient lookup and tenant/principal isolation indices
CREATE INDEX IF NOT EXISTS idx_rag_sessions_tenant_principal
ON rag_conversation_sessions (tenant_id, principal_id);

-- Periodic TTL purge index
CREATE INDEX IF NOT EXISTS idx_rag_sessions_expires_at
ON rag_conversation_sessions (expires_at);
