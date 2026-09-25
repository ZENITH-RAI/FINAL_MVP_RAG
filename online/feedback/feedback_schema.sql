-- =============================================================================
-- PostgreSQL Schema for Privacy-Conscious RAG Feedback and Review Lifecycle
-- Database: Ragstore
-- =============================================================================

-- 1. User Feedback Records Table
CREATE TABLE IF NOT EXISTS rag_user_feedback (
    feedback_id VARCHAR(64) PRIMARY KEY,
    request_id VARCHAR(128) NOT NULL,
    tenant_id VARCHAR(64) NOT NULL,
    principal_id VARCHAR(128),
    rating INT CHECK (rating >= 1 AND rating <= 5),
    issue_type VARCHAR(64),
    issue_description TEXT,
    query_sanitized TEXT NOT NULL,
    answer_snippet TEXT NOT NULL,
    pipeline_version VARCHAR(64) NOT NULL DEFAULT 'v1',
    model_version VARCHAR(64) NOT NULL DEFAULT 'gemini-2.5',
    prompt_version VARCHAR(64) NOT NULL DEFAULT 'Phase10ZeroHallucinationPrompt_v2',
    corpus_version VARCHAR(64) NOT NULL DEFAULT 'initial',
    index_configuration JSONB NOT NULL DEFAULT '{}'::jsonb,
    quality_state VARCHAR(32) NOT NULL DEFAULT 'passed',
    retrieved_evidence_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    citation_doc_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    stage_latencies JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_refusal BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    expires_at TIMESTAMPTZ NOT NULL,
    is_deleted BOOLEAN NOT NULL DEFAULT FALSE
);

-- Indexes for Tenant Queries and Expiry Cleanup
CREATE INDEX IF NOT EXISTS idx_feedback_tenant_created 
ON rag_user_feedback (tenant_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_feedback_request 
ON rag_user_feedback (request_id);

CREATE INDEX IF NOT EXISTS idx_feedback_expires_at 
ON rag_user_feedback (expires_at);

-- 2. Human Review Records Table
CREATE TABLE IF NOT EXISTS rag_feedback_reviews (
    review_id VARCHAR(64) PRIMARY KEY,
    feedback_id VARCHAR(64) NOT NULL REFERENCES rag_user_feedback(feedback_id) ON DELETE CASCADE,
    tenant_id VARCHAR(64) NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'new', -- new, triaged, needs_source_review, accepted_as_eval_case, rejected, fixed, verified
    severity VARCHAR(32) NOT NULL DEFAULT 'medium', -- low, medium, high, critical
    reviewer_id VARCHAR(128) NOT NULL,
    expected_answer_notes TEXT,
    expected_doc_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    expected_chunk_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    expected_evidence JSONB NOT NULL DEFAULT '[]'::jsonb,
    forbidden_doc_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    expected_refusal BOOLEAN NOT NULL DEFAULT FALSE,
    target_query_category VARCHAR(64) NOT NULL DEFAULT 'direct_lookup',
    review_notes TEXT,
    revisions JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_reviews_tenant_status 
ON rag_feedback_reviews (tenant_id, status);

CREATE INDEX IF NOT EXISTS idx_reviews_feedback_id 
ON rag_feedback_reviews (feedback_id);
