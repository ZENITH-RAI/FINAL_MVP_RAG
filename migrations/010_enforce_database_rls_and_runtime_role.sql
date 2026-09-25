-- =============================================================================
-- Migration 010: Complete Database-Enforced Tenant Isolation, RLS & Runtime Role
-- Description:
--   1. Enables and FORCES PostgreSQL Row-Level Security (RLS) on ALL tables
--      containing tenant-scoped data to ensure all roles (including table owner)
--      are strictly bound to RLS policies.
--   2. Establishes uniform, bullet-proof RLS policies (SELECT, INSERT, UPDATE, DELETE)
--      using app.current_tenant and audited app.is_platform_admin settings.
--   3. Revokes all permissions from the default PUBLIC role to enforce least-privilege.
--   4. Creates/configures the dedicated non-superuser, non-owner application runtime
--      role (rag_app_runtime) with NOBYPASSRLS and grants required CRUD permissions.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. DEDICATED LEAST-PRIVILEGE RUNTIME APPLICATION DATABASE ROLE
-- -----------------------------------------------------------------------------
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'rag_app_runtime') THEN
        CREATE ROLE rag_app_runtime WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS;
    ELSE
        ALTER ROLE rag_app_runtime WITH NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS;
    END IF;
END $$;

-- Revoke broad default permissions from PUBLIC pseudo-role
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM PUBLIC;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA public FROM PUBLIC;

-- Grant minimal necessary schema usage
GRANT USAGE ON SCHEMA public TO rag_app_runtime;

-- Grant CRUD operations on all existing tables in public schema
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO rag_app_runtime;

-- Grant usage and select on all existing sequences in public schema
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO rag_app_runtime;

-- Grant execute on all existing functions in public schema
GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO rag_app_runtime;

-- Ensure future tables, sequences, and functions automatically grant least-privilege to rag_app_runtime
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO rag_app_runtime;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT USAGE, SELECT ON SEQUENCES TO rag_app_runtime;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT EXECUTE ON FUNCTIONS TO rag_app_runtime;


-- -----------------------------------------------------------------------------
-- 2. ENABLE & FORCE ROW LEVEL SECURITY ON EVERY TENANT-SCOPED TABLE
-- -----------------------------------------------------------------------------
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
            -- 1. Enable RLS
            EXECUTE format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY;', tbl);
            
            -- 2. FORCE RLS so table owner and runtime roles cannot bypass policies
            EXECUTE format('ALTER TABLE public.%I FORCE ROW LEVEL SECURITY;', tbl);

            -- 3. Drop any legacy or weak policies
            EXECUTE format('DROP POLICY IF EXISTS rls_tenant_%I ON public.%I;', tbl, tbl);
            EXECUTE format('DROP POLICY IF EXISTS tenant_isolation_%I ON public.%I;', tbl, tbl);
            EXECUTE format('DROP POLICY IF EXISTS rls_tenant_lifecycle_events ON public.%I;', tbl);
            EXECUTE format('DROP POLICY IF EXISTS rls_tenant_ingestion_jobs ON public.%I;', tbl);

            -- 4. Create uniform fail-closed RLS policy
            -- NULLIF ensures empty string does NOT match; admin override requires explicit 'true'
            EXECUTE format('
                CREATE POLICY rls_tenant_%I ON public.%I
                    FOR ALL
                    USING (
                        tenant_id = NULLIF(current_setting(''app.current_tenant'', true), '''')
                        OR current_setting(''app.is_platform_admin'', true) = ''true''
                    )
                    WITH CHECK (
                        tenant_id = NULLIF(current_setting(''app.current_tenant'', true), '''')
                        OR current_setting(''app.is_platform_admin'', true) = ''true''
                    );
            ', tbl, tbl);
        END IF;
    END LOOP;
END $$;
