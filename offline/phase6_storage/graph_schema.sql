-- =============================================================================
-- Evidence-Backed Knowledge Graph Schema for Multi-Tenant Enterprise GraphRAG
-- Database: Ragstore
-- Supports: Evidence provenance, Multi-hop traversal, Document Lifecycle & Staleness
-- =============================================================================

-- 1. Ensure pgvector extension is enabled
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Knowledge Graph Nodes (Canonical Entities)
CREATE TABLE IF NOT EXISTS kg_nodes (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id VARCHAR(64) NOT NULL,
    entity_name VARCHAR(256) NOT NULL,
    canonical_key VARCHAR(256),
    entity_type VARCHAR(64) NOT NULL DEFAULT 'CONCEPT', -- PERSON, ORGANIZATION, CONCEPT, SYSTEM, LOCATION, etc.
    description TEXT,
    confidence FLOAT NOT NULL DEFAULT 1.0,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    aliases JSONB NOT NULL DEFAULT '[]'::jsonb,
    embedding vector(768),
    source_doc_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_chunk_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Migration / column additions for existing kg_nodes
ALTER TABLE kg_nodes ADD COLUMN IF NOT EXISTS canonical_key VARCHAR(256);
ALTER TABLE kg_nodes ADD COLUMN IF NOT EXISTS confidence FLOAT DEFAULT 1.0;
ALTER TABLE kg_nodes ADD COLUMN IF NOT EXISTS is_active BOOLEAN DEFAULT TRUE;
ALTER TABLE kg_nodes ADD COLUMN IF NOT EXISTS aliases JSONB DEFAULT '[]'::jsonb;
UPDATE kg_nodes SET canonical_key = LOWER(entity_name) WHERE canonical_key IS NULL;

-- 3. Node-Level Evidence Records (Document & Chunk Provenance)
CREATE TABLE IF NOT EXISTS kg_node_evidence (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id VARCHAR(64) NOT NULL,
    node_id UUID REFERENCES kg_nodes(id) ON DELETE CASCADE,
    doc_id VARCHAR(128) NOT NULL,
    version_id VARCHAR(64) NOT NULL DEFAULT 'v1',
    chunk_id VARCHAR(128) NOT NULL,
    page INT,
    section TEXT,
    evidence_excerpt TEXT NOT NULL,
    confidence FLOAT NOT NULL DEFAULT 1.0,
    extraction_model VARCHAR(128),
    prompt_version VARCHAR(64),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 4. Knowledge Graph Edges (Directed Relationships)
CREATE TABLE IF NOT EXISTS kg_edges (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id VARCHAR(64) NOT NULL,
    source_entity VARCHAR(256) NOT NULL,
    target_entity VARCHAR(256) NOT NULL,
    source_canonical_key VARCHAR(256),
    target_canonical_key VARCHAR(256),
    relation_type VARCHAR(128) NOT NULL,
    description TEXT,
    weight FLOAT NOT NULL DEFAULT 1.0, -- Calibrated confidence / strength
    confidence FLOAT NOT NULL DEFAULT 1.0,
    active_evidence_count INT NOT NULL DEFAULT 1,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    source_doc_id VARCHAR(128),
    source_chunk_id VARCHAR(128),
    source_doc_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_chunk_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Migration / column additions for existing kg_edges
ALTER TABLE kg_edges ADD COLUMN IF NOT EXISTS source_canonical_key VARCHAR(256);
ALTER TABLE kg_edges ADD COLUMN IF NOT EXISTS target_canonical_key VARCHAR(256);
ALTER TABLE kg_edges ADD COLUMN IF NOT EXISTS confidence FLOAT DEFAULT 1.0;
ALTER TABLE kg_edges ADD COLUMN IF NOT EXISTS active_evidence_count INT DEFAULT 1;
ALTER TABLE kg_edges ADD COLUMN IF NOT EXISTS is_active BOOLEAN DEFAULT TRUE;
UPDATE kg_edges SET source_canonical_key = LOWER(source_entity) WHERE source_canonical_key IS NULL;
UPDATE kg_edges SET target_canonical_key = LOWER(target_entity) WHERE target_canonical_key IS NULL;

-- 5. Edge-Level Evidence Records (Multi-Document Provenance per Relationship)
CREATE TABLE IF NOT EXISTS kg_edge_evidence (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id VARCHAR(64) NOT NULL,
    edge_id UUID REFERENCES kg_edges(id) ON DELETE CASCADE,
    doc_id VARCHAR(128) NOT NULL,
    version_id VARCHAR(64) NOT NULL DEFAULT 'v1',
    chunk_id VARCHAR(128) NOT NULL,
    page INT,
    section TEXT,
    evidence_excerpt TEXT NOT NULL,
    confidence FLOAT NOT NULL DEFAULT 1.0,
    extraction_model VARCHAR(128),
    prompt_version VARCHAR(64),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 6. High-Performance Indexes for Graph Traversal & Evidence Auditing
CREATE INDEX IF NOT EXISTS idx_kg_nodes_lookup 
ON kg_nodes (tenant_id, canonical_key);

CREATE INDEX IF NOT EXISTS idx_kg_nodes_active 
ON kg_nodes (tenant_id, is_active);

CREATE INDEX IF NOT EXISTS idx_kg_edges_source 
ON kg_edges (tenant_id, source_canonical_key);

CREATE INDEX IF NOT EXISTS idx_kg_edges_target 
ON kg_edges (tenant_id, target_canonical_key);

CREATE INDEX IF NOT EXISTS idx_kg_edges_active 
ON kg_edges (tenant_id, is_active);

CREATE INDEX IF NOT EXISTS idx_kg_edges_relation 
ON kg_edges (tenant_id, relation_type);

CREATE INDEX IF NOT EXISTS idx_kg_edge_ev_lookup 
ON kg_edge_evidence (tenant_id, doc_id, is_active);

CREATE INDEX IF NOT EXISTS idx_kg_edge_ev_chunk 
ON kg_edge_evidence (tenant_id, chunk_id);

CREATE INDEX IF NOT EXISTS idx_kg_node_ev_lookup 
ON kg_node_evidence (tenant_id, doc_id, is_active);
