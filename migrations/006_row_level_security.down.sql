-- =============================================================================
-- Rollback Migration 006: Row-Level Security (RLS) Tenant Isolation Policies
-- =============================================================================

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'document_chunks') THEN
        DROP POLICY IF EXISTS tenant_isolation_chunks ON document_chunks;
        ALTER TABLE document_chunks DISABLE ROW LEVEL SECURITY;
    END IF;

    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'document_versions') THEN
        DROP POLICY IF EXISTS tenant_isolation_versions ON document_versions;
        ALTER TABLE document_versions DISABLE ROW LEVEL SECURITY;
    END IF;

    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'kg_nodes') THEN
        DROP POLICY IF EXISTS tenant_isolation_kg_nodes ON kg_nodes;
        ALTER TABLE kg_nodes DISABLE ROW LEVEL SECURITY;
    END IF;

    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'kg_edges') THEN
        DROP POLICY IF EXISTS tenant_isolation_kg_edges ON kg_edges;
        ALTER TABLE kg_edges DISABLE ROW LEVEL SECURITY;
    END IF;

    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'kg_edge_evidence') THEN
        DROP POLICY IF EXISTS tenant_isolation_kg_evidence ON kg_edge_evidence;
        ALTER TABLE kg_edge_evidence DISABLE ROW LEVEL SECURITY;
    END IF;

    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'query_cache') THEN
        DROP POLICY IF EXISTS tenant_isolation_query_cache ON query_cache;
        ALTER TABLE query_cache DISABLE ROW LEVEL SECURITY;
    END IF;

    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'rag_sessions') THEN
        DROP POLICY IF EXISTS tenant_isolation_rag_sessions ON rag_sessions;
        ALTER TABLE rag_sessions DISABLE ROW LEVEL SECURITY;
    END IF;

    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'rag_user_feedback') THEN
        DROP POLICY IF EXISTS tenant_isolation_feedback ON rag_user_feedback;
        ALTER TABLE rag_user_feedback DISABLE ROW LEVEL SECURITY;
    END IF;

    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'rag_feedback_reviews') THEN
        DROP POLICY IF EXISTS tenant_isolation_reviews ON rag_feedback_reviews;
        ALTER TABLE rag_feedback_reviews DISABLE ROW LEVEL SECURITY;
    END IF;
END $$;
