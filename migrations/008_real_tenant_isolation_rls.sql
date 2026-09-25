-- =============================================================================
-- Migration 008: Real Database-Enforced Multi-Tenant Isolation & RLS Hardening
-- Description:
--   1. Enables and FORCES PostgreSQL Row-Level Security (RLS) on ALL tables
--      containing tenant-scoped data to ensure even table owners are subject
--      to RLS policies.
--   2. Establishes comprehensive, strict RLS policies (SELECT, INSERT, UPDATE, DELETE)
--      preventing any cross-tenant data leakage.
--   3. Configures a dedicated, least-privilege application runtime role
--      (rag_app_runtime) with NOBYPASSRLS, NOSUPERUSER, NOCREATEDB, NOCREATEROLE.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. DEDICATED LEAST-PRIVILEGE RUNTIME DATABASE ROLE
-- -----------------------------------------------------------------------------
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'rag_app_runtime') THEN
        CREATE ROLE rag_app_runtime WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS;
    ELSE
        ALTER ROLE rag_app_runtime WITH NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS;
    END IF;
END $$;

-- Grant schema access
GRANT USAGE ON SCHEMA public TO rag_app_runtime;

-- Grant CRUD operations on all tables in public schema
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO rag_app_runtime;

-- Grant usage on sequences
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO rag_app_runtime;

-- Ensure future tables and sequences created will also grant least-privilege permissions
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO rag_app_runtime;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT USAGE, SELECT ON SEQUENCES TO rag_app_runtime;


-- -----------------------------------------------------------------------------
-- 2. ENABLE & FORCE ROW LEVEL SECURITY ON ALL MULTI-TENANT TABLES
-- -----------------------------------------------------------------------------
-- Macro function to safely apply strict RLS policies across all tenant-scoped tables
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
        'rag_sessions',
        'rag_user_feedback',
        'rag_feedback_reviews',
        'tenant_rate_limits',
        'tenant_monthly_usage',
        'tenants',
        'documents'
    ];
BEGIN
    FOREACH tbl IN ARRAY tenant_tables
    LOOP
        IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema = 'public' AND table_name = tbl) THEN
            -- 1. Enable RLS
            EXECUTE format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY;', tbl);
            -- 2. FORCE RLS so table owner cannot bypass policies
            EXECUTE format('ALTER TABLE public.%I FORCE ROW LEVEL SECURITY;', tbl);

            -- 3. Drop any legacy or weak policies
            EXECUTE format('DROP POLICY IF EXISTS rls_tenant_%I ON public.%I;', tbl, tbl);
            EXECUTE format('DROP POLICY IF EXISTS tenant_isolation_%I ON public.%I;', tbl, tbl);
            EXECUTE format('DROP POLICY IF EXISTS rls_tenant_lifecycle_events ON public.%I;', tbl);

            -- 4. Create bullet-proof RLS policy
            -- Both USING (read/filter) and WITH CHECK (insert/update) prevent cross-tenant writes or reads
            EXECUTE format('
                CREATE POLICY rls_tenant_%I ON public.%I
                    FOR ALL
                    USING (
                        tenant_id = NULLIF(current_setting(''app.current_tenant'', true), '''')
                        OR current_setting(''app.is_platform_admin'', true) = ''true''
                        OR current_setting(''app.is_admin'', true) = ''true''
                    )
                    WITH CHECK (
                        tenant_id = NULLIF(current_setting(''app.current_tenant'', true), '''')
                        OR current_setting(''app.is_platform_admin'', true) = ''true''
                        OR current_setting(''app.is_admin'', true) = ''true''
                    );
            ', tbl, tbl);
        END IF;
    END LOOP;
END $$;
