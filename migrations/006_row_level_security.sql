-- =============================================================================
-- Migration 006: Row-Level Security (RLS) Tenant Isolation Policies
-- Description: Enables PostgreSQL Row-Level Security on all multi-tenant tables
--              and establishes tenant context policies based on session settings.
-- =============================================================================

-- 1. document_chunks
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'document_chunks') THEN
        ALTER TABLE document_chunks ENABLE ROW LEVEL SECURITY;
        DROP POLICY IF EXISTS tenant_isolation_chunks ON document_chunks;
        CREATE POLICY tenant_isolation_chunks ON document_chunks
            FOR ALL
            USING (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            )
            WITH CHECK (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            );
    END IF;
END $$;

-- 2. document_versions
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'document_versions') THEN
        ALTER TABLE document_versions ENABLE ROW LEVEL SECURITY;
        DROP POLICY IF EXISTS tenant_isolation_versions ON document_versions;
        CREATE POLICY tenant_isolation_versions ON document_versions
            FOR ALL
            USING (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            )
            WITH CHECK (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            );
    END IF;
END $$;

-- 3. Knowledge Graph: kg_nodes, kg_edges, kg_edge_evidence
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'kg_nodes') THEN
        ALTER TABLE kg_nodes ENABLE ROW LEVEL SECURITY;
        DROP POLICY IF EXISTS tenant_isolation_kg_nodes ON kg_nodes;
        CREATE POLICY tenant_isolation_kg_nodes ON kg_nodes
            FOR ALL
            USING (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            )
            WITH CHECK (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            );
    END IF;

    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'kg_edges') THEN
        ALTER TABLE kg_edges ENABLE ROW LEVEL SECURITY;
        DROP POLICY IF EXISTS tenant_isolation_kg_edges ON kg_edges;
        CREATE POLICY tenant_isolation_kg_edges ON kg_edges
            FOR ALL
            USING (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            )
            WITH CHECK (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            );
    END IF;

    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'kg_edge_evidence') THEN
        ALTER TABLE kg_edge_evidence ENABLE ROW LEVEL SECURITY;
        DROP POLICY IF EXISTS tenant_isolation_kg_evidence ON kg_edge_evidence;
        CREATE POLICY tenant_isolation_kg_evidence ON kg_edge_evidence
            FOR ALL
            USING (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            )
            WITH CHECK (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            );
    END IF;
END $$;

-- 4. Semantic Cache: query_cache
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'query_cache') THEN
        ALTER TABLE query_cache ENABLE ROW LEVEL SECURITY;
        DROP POLICY IF EXISTS tenant_isolation_query_cache ON query_cache;
        CREATE POLICY tenant_isolation_query_cache ON query_cache
            FOR ALL
            USING (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            )
            WITH CHECK (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            );
    END IF;
END $$;

-- 5. Conversation Sessions: rag_sessions
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'rag_sessions') THEN
        ALTER TABLE rag_sessions ENABLE ROW LEVEL SECURITY;
        DROP POLICY IF EXISTS tenant_isolation_rag_sessions ON rag_sessions;
        CREATE POLICY tenant_isolation_rag_sessions ON rag_sessions
            FOR ALL
            USING (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            )
            WITH CHECK (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            );
    END IF;
END $$;

-- 6. Feedback and Reviews
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'rag_user_feedback') THEN
        ALTER TABLE rag_user_feedback ENABLE ROW LEVEL SECURITY;
        DROP POLICY IF EXISTS tenant_isolation_feedback ON rag_user_feedback;
        CREATE POLICY tenant_isolation_feedback ON rag_user_feedback
            FOR ALL
            USING (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            )
            WITH CHECK (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            );
    END IF;

    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'rag_feedback_reviews') THEN
        ALTER TABLE rag_feedback_reviews ENABLE ROW LEVEL SECURITY;
        DROP POLICY IF EXISTS tenant_isolation_reviews ON rag_feedback_reviews;
        CREATE POLICY tenant_isolation_reviews ON rag_feedback_reviews
            FOR ALL
            USING (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            )
            WITH CHECK (
                tenant_id = NULLIF(current_setting('app.current_tenant', true), '')
                OR current_setting('app.is_admin', true) = 'true'
            );
    END IF;
END $$;
