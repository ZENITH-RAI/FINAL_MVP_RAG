-- =============================================================================
-- Migration 004 Rollback: Drop rag_conversation_sessions table
-- =============================================================================

DROP TABLE IF EXISTS rag_conversation_sessions CASCADE;
