-- =============================================================================
-- Migration 002 Rollback: Drop knowledge graph and evidence tables
-- =============================================================================

DROP TABLE IF EXISTS kg_edge_evidence CASCADE;
DROP TABLE IF EXISTS kg_edges CASCADE;
DROP TABLE IF EXISTS kg_node_evidence CASCADE;
DROP TABLE IF EXISTS kg_nodes CASCADE;
