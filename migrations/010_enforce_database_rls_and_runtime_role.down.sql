-- =============================================================================
-- Migration 010 Down: Rollback Complete Database-Enforced Tenant Isolation
-- Description: Reverts FORCE ROW LEVEL SECURITY and drops Migration 010 RLS policies.
-- =============================================================================

DO $$
DECLARE
    tbl text;
    tenant_tables text[] := ARRAY[
        'document_chunks',
        'document_versions',
        'tenant_corpus_state',
        'document_lifecycle_events',
        'kg_nodes',
        'kg_node_evidence',
        'kg_edges',
        'kg_edge_evidence',
        'query_cache',
        'rag_conversation_sessions',
        'rag_user_feedback',
        'rag_feedback_reviews',
        'tenant_rate_limits',
        'tenant_monthly_usage',
        'ingestion_jobs',
        'tenants',
        'documents'
    ];
BEGIN
    FOREACH tbl IN ARRAY tenant_tables
    LOOP
        IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name = tbl) THEN
            EXECUTE format('DROP POLICY IF EXISTS rls_tenant_%I ON public.%I;', tbl, tbl);
            EXECUTE format('ALTER TABLE public.%I NO FORCE ROW LEVEL SECURITY;', tbl);
        END IF;
    END LOOP;
END $$;
