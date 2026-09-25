-- =============================================================================
-- Migration 005 Rollback: Drop feedback and review tables
-- =============================================================================

DROP TABLE IF EXISTS rag_feedback_reviews CASCADE;
DROP TABLE IF EXISTS rag_user_feedback CASCADE;
