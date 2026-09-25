"""
PostgreSQL-backed Knowledge Graph Storage, Provenance Tracking, and Multi-Hop Traversal Engine.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import psycopg2
from psycopg2.extras import execute_values

from .entity_resolution import canonicalize_entity_name
from .schemas import (
    DocumentGraphBundle,
    EntityNode,
    EvidenceRecord,
    RelationshipEdge,
    calculate_relationship_confidence,
)

logger = logging.getLogger(__name__)


def init_graph_db(config=None, schema_file: Optional[Path] = None) -> None:
    """Executes graph_schema.sql to create kg_nodes, kg_edges, and evidence tables."""
    try:
        from core.config import get_config
        db_cfg = get_config().db
    except Exception:
        db_cfg = None

    import os
    conn = psycopg2.connect(
        host=db_cfg.host if db_cfg else os.getenv("POSTGRES_HOST", "localhost"),
        port=db_cfg.port if db_cfg else int(os.getenv("POSTGRES_PORT", 5432)),
        user=db_cfg.user if db_cfg else os.getenv("POSTGRES_USER", "postgres"),
        password=db_cfg.password if db_cfg else os.getenv("POSTGRES_PASSWORD", ""),
        dbname=db_cfg.database if db_cfg else os.getenv("POSTGRES_DB", "Ragstore"),
    )
    try:
        if schema_file is not None:
            if not schema_file.exists():
                raise FileNotFoundError(f"Graph schema file not found at: {schema_file}")
            with open(schema_file, "r", encoding="utf-8") as f:
                sql = f.read()
            with conn.cursor() as cur:
                cur.execute(sql)
            conn.commit()
            logger.info("[GRAPH_STORE] Successfully initialized Knowledge Graph tables from custom schema.")
        else:
            try:
                from migrations.runner import apply_migrations
                applied = apply_migrations(conn)
                if applied:
                    logger.info(f"[GRAPH_STORE] Successfully applied migrations {applied}.")
                else:
                    logger.info("[GRAPH_STORE] Database schema is already up to date.")
            except Exception as mig_err:
                logger.warning(f"[GRAPH_STORE] Migration runner fallback ({mig_err}), executing graph_schema.sql directly...")
                target_schema = Path(__file__).resolve().parent.parent / "phase6_storage" / "graph_schema.sql"
                if target_schema.exists():
                    with open(target_schema, "r", encoding="utf-8") as f:
                        sql = f.read()
                    with conn.cursor() as cur:
                        cur.execute(sql)
                    conn.commit()
                    logger.info("[GRAPH_STORE] Successfully executed graph_schema.sql fallback.")
    finally:
        conn.close()


def set_connection_tenant_context(
    conn: psycopg2.extensions.connection,
    tenant_id: Optional[str] = None,
    is_platform_admin: bool = False,
) -> None:
    """Sets PostgreSQL Row-Level Security (RLS) session parameters on a psycopg2 connection."""
    with conn.cursor() as cur:
        if tenant_id:
            cur.execute("SELECT set_config('app.current_tenant', %s, false);", (str(tenant_id).strip(),))
        if is_platform_admin:
            cur.execute("SELECT set_config('app.is_platform_admin', 'true', false);")
            cur.execute("SELECT set_config('app.is_admin', 'true', false);")


def reset_connection_tenant_context(conn: psycopg2.extensions.connection) -> None:
    """Safely clears PostgreSQL session tenant and admin parameters on a psycopg2 connection."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT set_config('app.current_tenant', '', false), "
                "set_config('app.is_platform_admin', 'false', false), "
                "set_config('app.is_admin', 'false', false);"
            )
    except Exception:
        pass


class GraphStore:
    """Enterprise PostgreSQL Knowledge Graph manager for multi-tenant GraphRAG with evidence provenance."""

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        database: Optional[str] = None,
    ):
        try:
            from core.config import get_config
            cfg = get_config().db
        except Exception:
            cfg = None

        import os
        self.host = host or (cfg.host if cfg else os.getenv("POSTGRES_HOST", "localhost"))
        self.port = int(port or (cfg.port if cfg else int(os.getenv("POSTGRES_PORT", 5432))))
        self.user = user or (cfg.user if cfg else os.getenv("POSTGRES_USER", "postgres"))
        self.password = password or (cfg.password if cfg else os.getenv("POSTGRES_PASSWORD", ""))
        self.database = database or (cfg.database if cfg else os.getenv("POSTGRES_DB", "Ragstore"))

    def _get_conn(self, tenant_id: Optional[str] = None, is_platform_admin: bool = False):
        conn = psycopg2.connect(
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password,
            dbname=self.database,
        )
        if tenant_id or is_platform_admin:
            set_connection_tenant_context(conn, tenant_id=tenant_id, is_platform_admin=is_platform_admin)
        return conn

    def replace_graph_bundle_for_document(
        self,
        bundle: DocumentGraphBundle,
        version_id: Optional[str] = None,
    ) -> Tuple[int, int]:
        """
        Atomically replaces all graph nodes, edges, and evidence records for a specific document.
        Purges obsolete evidence previously contributed by bundle.doc_id.
        Preserves edges corroborated by other documents while recalibrating confidence.
        """
        conn = self._get_conn(tenant_id=bundle.tenant_id)
        nodes_upserted = 0
        edges_upserted = 0
        target_version = version_id or bundle.version_id

        try:
            with conn.cursor() as cur:
                # 1. Clean up obsolete edges directly mapped to this document (backwards compatibility)
                cur.execute(
                    """
                    DELETE FROM kg_edges
                    WHERE tenant_id = %s AND source_doc_id = %s;
                    """,
                    (bundle.tenant_id, bundle.doc_id),
                )

                # 2. Prune bundle.doc_id from existing nodes' source_doc_ids
                cur.execute(
                    """
                    UPDATE kg_nodes
                    SET source_doc_ids = (
                        SELECT COALESCE(jsonb_agg(elem), '[]'::jsonb)
                        FROM jsonb_array_elements_text(source_doc_ids) elem
                        WHERE elem != %s
                    ),
                    updated_at = CURRENT_TIMESTAMP
                    WHERE tenant_id = %s AND source_doc_ids ? %s;
                    """,
                    (bundle.doc_id, bundle.tenant_id, bundle.doc_id),
                )

                # 3. Clean up edge and node evidence records for this document
                try:
                    cur.execute(
                        """
                        DELETE FROM kg_edge_evidence
                        WHERE tenant_id = %s AND doc_id = %s;
                        """,
                        (bundle.tenant_id, bundle.doc_id),
                    )
                    cur.execute(
                        """
                        DELETE FROM kg_node_evidence
                        WHERE tenant_id = %s AND doc_id = %s;
                        """,
                        (bundle.tenant_id, bundle.doc_id),
                    )
                except Exception as ev_clean_err:
                    logger.debug(f"[GRAPH_STORE] Evidence table cleanup skipped: {ev_clean_err}")

                # 4. Upsert newly extracted nodes and store node evidence
                for node in bundle.nodes:
                    if node.is_quarantined:
                        continue

                    disp_name, c_key = canonicalize_entity_name(node.entity_name, node.entity_type)
                    doc_ids_json = json.dumps([bundle.doc_id])
                    chunk_ids_json = json.dumps([node.source_chunk_id] if node.source_chunk_id else [])

                    cur.execute(
                        """
                        INSERT INTO kg_nodes (tenant_id, entity_name, canonical_key, entity_type, description, confidence, is_active, source_doc_ids, source_chunk_ids)
                        VALUES (%s, %s, %s, %s, %s, %s, TRUE, %s::jsonb, %s::jsonb)
                        ON CONFLICT (tenant_id, entity_name) DO UPDATE SET
                            canonical_key = EXCLUDED.canonical_key,
                            entity_type = EXCLUDED.entity_type,
                            description = COALESCE(EXCLUDED.description, kg_nodes.description),
                            confidence = EXCLUDED.confidence,
                            is_active = TRUE,
                            source_doc_ids = (
                                SELECT jsonb_agg(DISTINCT elem)
                                FROM jsonb_array_elements(kg_nodes.source_doc_ids || EXCLUDED.source_doc_ids) elem
                            ),
                            source_chunk_ids = (
                                SELECT jsonb_agg(DISTINCT elem)
                                FROM jsonb_array_elements(kg_nodes.source_chunk_ids || EXCLUDED.source_chunk_ids) elem
                            ),
                            updated_at = CURRENT_TIMESTAMP
                        RETURNING id;
                        """,
                        (
                            bundle.tenant_id,
                            disp_name,
                            c_key,
                            node.entity_type,
                            node.description,
                            node.confidence,
                            doc_ids_json,
                            chunk_ids_json,
                        ),
                    )
                    node_row = cur.fetchone()
                    node_id = str(node_row[0]) if node_row else None
                    nodes_upserted += 1

                    # Insert node evidence
                    if node_id and node.evidence:
                        for ev in node.evidence:
                            try:
                                cur.execute(
                                    """
                                    INSERT INTO kg_node_evidence (tenant_id, node_id, doc_id, version_id, chunk_id, page, section, evidence_excerpt, confidence, extraction_model, prompt_version, is_active)
                                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE);
                                    """,
                                    (
                                        bundle.tenant_id,
                                        node_id,
                                        ev.doc_id or bundle.doc_id,
                                        ev.version_id or target_version,
                                        ev.chunk_id or (node.source_chunk_id or "chunk_unknown"),
                                        ev.page,
                                        ev.section,
                                        ev.evidence_excerpt,
                                        ev.confidence,
                                        ev.extraction_model,
                                        ev.prompt_version,
                                    ),
                                )
                            except Exception as n_ev_err:
                                logger.debug(f"[GRAPH_STORE] Node evidence insert skipped: {n_ev_err}")

                # 5. Insert new edges and store edge evidence
                for edge in bundle.edges:
                    if edge.is_quarantined:
                        continue

                    disp_s, key_s = canonicalize_entity_name(edge.source_entity)
                    disp_t, key_t = canonicalize_entity_name(edge.target_entity)

                    # Compute calibrated confidence from evidence if present
                    if edge.evidence:
                        calibrated_conf, active_count = calculate_relationship_confidence(edge.evidence)
                    else:
                        calibrated_conf = edge.confidence or edge.weight
                        active_count = 1

                    cur.execute(
                        """
                        INSERT INTO kg_edges (tenant_id, source_entity, target_entity, source_canonical_key, target_canonical_key, relation_type, description, weight, confidence, active_evidence_count, is_active, source_doc_id, source_chunk_id)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE, %s, %s)
                        ON CONFLICT (tenant_id, source_entity, target_entity, relation_type) DO UPDATE SET
                            source_canonical_key = EXCLUDED.source_canonical_key,
                            target_canonical_key = EXCLUDED.target_canonical_key,
                            weight = EXCLUDED.weight,
                            confidence = EXCLUDED.confidence,
                            active_evidence_count = kg_edges.active_evidence_count + 1,
                            is_active = TRUE,
                            description = COALESCE(EXCLUDED.description, kg_edges.description),
                            source_doc_id = EXCLUDED.source_doc_id,
                            source_chunk_id = EXCLUDED.source_chunk_id,
                            updated_at = CURRENT_TIMESTAMP
                        RETURNING id;
                        """,
                        (
                            bundle.tenant_id,
                            disp_s,
                            disp_t,
                            key_s,
                            key_t,
                            edge.relation_type,
                            edge.description,
                            calibrated_conf,
                            calibrated_conf,
                            active_count,
                            edge.source_doc_id or bundle.doc_id,
                            edge.source_chunk_id,
                        ),
                    )
                    edge_row = cur.fetchone()
                    edge_id = str(edge_row[0]) if edge_row else None
                    edges_upserted += 1

                    # Insert edge evidence records
                    if edge_id and edge.evidence:
                        for ev in edge.evidence:
                            try:
                                cur.execute(
                                    """
                                    INSERT INTO kg_edge_evidence (tenant_id, edge_id, doc_id, version_id, chunk_id, page, section, evidence_excerpt, confidence, extraction_model, prompt_version, is_active)
                                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE);
                                    """,
                                    (
                                        bundle.tenant_id,
                                        edge_id,
                                        ev.doc_id or bundle.doc_id,
                                        ev.version_id or target_version,
                                        ev.chunk_id or (edge.source_chunk_id or "chunk_unknown"),
                                        ev.page,
                                        ev.section,
                                        ev.evidence_excerpt,
                                        ev.confidence,
                                        ev.extraction_model,
                                        ev.prompt_version,
                                    ),
                                )
                            except Exception as e_ev_err:
                                logger.debug(f"[GRAPH_STORE] Edge evidence insert skipped: {e_ev_err}")

            conn.commit()
            return nodes_upserted, edges_upserted
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            reset_connection_tenant_context(conn)
            conn.close()

    def ingest_graph_bundle(
        self,
        bundle: DocumentGraphBundle,
        replace_for_doc: bool = True,
        version_id: Optional[str] = None,
    ) -> Tuple[int, int]:
        """
        Upserts all entities (nodes) and relationships (edges) for a document.
        When replace_for_doc is True (default), performs atomic replacement for bundle.doc_id.
        """
        if not bundle.nodes and not bundle.edges:
            return 0, 0

        if replace_for_doc:
            return self.replace_graph_bundle_for_document(bundle, version_id=version_id)

        # Non-replacing path delegates to replace_graph_bundle_for_document for consistency
        return self.replace_graph_bundle_for_document(bundle, version_id=version_id)

    def search_entities(
        self,
        tenant_id: str,
        query_entities: List[str],
        limit: int = 10,
        active_only: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Locates matching seed entities by exact name or canonical key match within tenant.
        """
        if not query_entities:
            return []

        conn = self._get_conn(tenant_id=tenant_id)
        try:
            with conn.cursor() as cur:
                clauses = []
                params: List[Any] = [tenant_id]
                for q in query_entities:
                    _, q_key = canonicalize_entity_name(q)
                    clauses.append("LOWER(entity_name) = LOWER(%s) OR canonical_key = %s OR entity_name ILIKE %s")
                    params.extend([q, q_key, f"%{q}%"])

                active_filter = "AND is_active = TRUE" if active_only else ""
                sql = f"""
                    SELECT id, entity_name, entity_type, description, source_chunk_ids, source_doc_ids, confidence
                    FROM kg_nodes
                    WHERE tenant_id = %s {active_filter} AND ({' OR '.join(clauses)})
                    LIMIT %s;
                """
                params.append(limit)
                cur.execute(sql, params)
                rows = cur.fetchall()

                results = []
                for r in rows:
                    results.append({
                        "id": str(r[0]),
                        "entity_name": r[1],
                        "entity_type": r[2],
                        "description": r[3],
                        "source_chunk_ids": r[4] or [],
                        "source_doc_ids": r[5] or [],
                        "confidence": float(r[6]) if len(r) > 6 and r[6] is not None else 1.0,
                    })
                return results
        finally:
            reset_connection_tenant_context(conn)
            conn.close()

    def traverse_subgraph(
        self,
        tenant_id: str,
        seed_entities: List[str],
        max_hops: int = 2,
        max_triples: int = 25,
        active_only: bool = True,
    ) -> Dict[str, Any]:
        """
        Performs multi-hop graph traversal starting from seed entities.
        Only traverses active relationships and gathers source evidence.
        """
        if not seed_entities:
            return {"triples": [], "connected_entities": [], "associated_chunk_ids": []}

        conn = self._get_conn(tenant_id=tenant_id)
        try:
            with conn.cursor() as cur:
                active_clause = "AND e.is_active = TRUE" if active_only else ""
                next_active_clause = "AND next_e.is_active = TRUE" if active_only else ""

                cte_sql = f"""
                WITH RECURSIVE graph_path AS (
                    -- Anchor member (Hop 1)
                    SELECT 
                        e.id,
                        e.source_entity,
                        e.target_entity,
                        e.relation_type,
                        e.description,
                        e.weight,
                        e.confidence,
                        e.source_chunk_id,
                        e.source_doc_id,
                        1 AS hop,
                        ARRAY[LOWER(e.source_entity), LOWER(e.target_entity)] AS visited
                    FROM kg_edges e
                    WHERE e.tenant_id = %s {active_clause}
                      AND (
                          LOWER(e.source_entity) = ANY(%s)
                          OR LOWER(e.target_entity) = ANY(%s)
                      )

                    UNION ALL

                    -- Recursive member (Hop 2 to max_hops)
                    SELECT 
                        next_e.id,
                        next_e.source_entity,
                        next_e.target_entity,
                        next_e.relation_type,
                        next_e.description,
                        next_e.weight,
                        next_e.confidence,
                        next_e.source_chunk_id,
                        next_e.source_doc_id,
                        gp.hop + 1 AS hop,
                        gp.visited || ARRAY[LOWER(next_e.source_entity), LOWER(next_e.target_entity)]
                    FROM kg_edges next_e
                    JOIN graph_path gp 
                      ON (
                          LOWER(next_e.source_entity) = LOWER(gp.target_entity)
                          OR LOWER(next_e.target_entity) = LOWER(gp.source_entity)
                          OR LOWER(next_e.source_entity) = LOWER(gp.source_entity)
                      )
                    WHERE next_e.tenant_id = %s {next_active_clause}
                      AND gp.hop < %s
                      AND NOT (LOWER(next_e.target_entity) = ANY(gp.visited) AND LOWER(next_e.source_entity) = ANY(gp.visited))
                )
                SELECT DISTINCT 
                    id,
                    source_entity,
                    target_entity,
                    relation_type,
                    description,
                    weight,
                    confidence,
                    source_chunk_id,
                    source_doc_id,
                    hop
                FROM graph_path
                ORDER BY confidence DESC, hop ASC
                LIMIT %s;
                """
                seeds_lower = [s.lower().strip() for s in seed_entities if s.strip()]
                cur.execute(
                    cte_sql,
                    (tenant_id, seeds_lower, seeds_lower, tenant_id, max_hops, max_triples),
                )
                rows = cur.fetchall()

                triples = []
                connected_entities: Set[str] = set(seeds_lower)
                associated_chunks: Set[str] = set()
                edge_ids: List[str] = []

                for r in rows:
                    e_id, src, tgt, rel, desc, weight, conf, ch_id, d_id, hop = r
                    edge_ids.append(str(e_id))
                    connected_entities.add(src)
                    connected_entities.add(tgt)
                    if ch_id:
                        associated_chunks.add(ch_id)

                    triples.append({
                        "edge_id": str(e_id),
                        "source": src,
                        "target": tgt,
                        "relation": rel,
                        "description": desc or "",
                        "weight": float(weight),
                        "confidence": float(conf if conf is not None else weight),
                        "source_chunk_id": ch_id,
                        "source_doc_id": d_id,
                        "hop": int(hop),
                        "evidence_records": [],
                    })

                # Fetch supporting evidence excerpts for these edges if kg_edge_evidence exists
                if edge_ids:
                    try:
                        cur.execute(
                            """
                            SELECT edge_id, doc_id, chunk_id, page, section, evidence_excerpt, confidence
                            FROM kg_edge_evidence
                            WHERE tenant_id = %s AND edge_id::text = ANY(%s) AND is_active = TRUE;
                            """,
                            (tenant_id, edge_ids),
                        )
                        ev_rows = cur.fetchall()
                        ev_by_edge: Dict[str, List[Dict[str, Any]]] = {}
                        for er in ev_rows:
                            eid = str(er[0])
                            if eid not in ev_by_edge:
                                ev_by_edge[eid] = []
                            ev_by_edge[eid].append({
                                "doc_id": er[1],
                                "chunk_id": er[2],
                                "page": er[3],
                                "section": er[4],
                                "evidence_excerpt": er[5],
                                "confidence": float(er[6]),
                            })
                            if er[2]:
                                associated_chunks.add(er[2])

                        for t in triples:
                            eid = t.get("edge_id")
                            if eid and eid in ev_by_edge:
                                t["evidence_records"] = ev_by_edge[eid]
                                # Populate excerpt on triple directly for convenience
                                if not t.get("evidence_excerpt") and ev_by_edge[eid]:
                                    t["evidence_excerpt"] = ev_by_edge[eid][0]["evidence_excerpt"]
                    except Exception as ev_err:
                        logger.debug(f"[GRAPH_STORE] Evidence lookup skipped: {ev_err}")

                return {
                    "triples": triples,
                    "connected_entities": list(connected_entities),
                    "associated_chunk_ids": list(associated_chunks),
                }
        finally:
            reset_connection_tenant_context(conn)
            conn.close()

    def reconcile_tenant_graph(
        self,
        tenant_id: str,
        active_doc_versions: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Reconciles knowledge graph facts against active corpus state.
        Deactivates orphaned facts whose source documents have been deleted or superseded.
        Recalculates edge confidence and active evidence counts.
        """
        conn = self._get_conn(tenant_id=tenant_id)
        stats = {
            "tenant_id": tenant_id,
            "stale_evidence_purged": 0,
            "deactivated_edges": 0,
            "active_edges": 0,
            "deactivated_nodes": 0,
            "active_nodes": 0,
        }

        try:
            with conn.cursor() as cur:
                # 1. Determine active document versions if not supplied
                if active_doc_versions is None:
                    cur.execute(
                        """
                        SELECT doc_id, version_id
                        FROM document_versions
                        WHERE tenant_id = %s AND state = 'active';
                        """,
                        (tenant_id,),
                    )
                    active_doc_versions = {r[0]: r[1] for r in cur.fetchall()}

                # 2. Deactivate edge evidence where document is not active or version is superseded
                try:
                    cur.execute(
                        """
                        SELECT id, doc_id, version_id
                        FROM kg_edge_evidence
                        WHERE tenant_id = %s AND is_active = TRUE;
                        """,
                        (tenant_id,),
                    )
                    for row in cur.fetchall():
                        ev_id, d_id, v_id = str(row[0]), row[1], row[2]
                        if d_id not in active_doc_versions or active_doc_versions[d_id] != v_id:
                            cur.execute(
                                """
                                UPDATE kg_edge_evidence
                                SET is_active = FALSE
                                WHERE id = %s;
                                """,
                                (ev_id,),
                            )
                            stats["stale_evidence_purged"] += 1
                except Exception as ev_err:
                    logger.debug(f"[GRAPH_STORE] Reconciliation edge evidence scan skipped: {ev_err}")

                # 3. Recalculate edge active counts and deactivate edges with 0 active evidence
                try:
                    cur.execute(
                        """
                        SELECT e.id, COUNT(ev.id) AS active_ev_count
                        FROM kg_edges e
                        LEFT JOIN kg_edge_evidence ev ON e.id = ev.edge_id AND ev.is_active = TRUE
                        WHERE e.tenant_id = %s
                        GROUP BY e.id;
                        """,
                        (tenant_id,),
                    )
                    for row in cur.fetchall():
                        e_id, count = str(row[0]), int(row[1])
                        is_active = count > 0
                        cur.execute(
                            """
                            UPDATE kg_edges
                            SET active_evidence_count = %s,
                                is_active = %s,
                                updated_at = CURRENT_TIMESTAMP
                            WHERE id = %s;
                            """,
                            (count, is_active, e_id),
                        )
                        if is_active:
                            stats["active_edges"] += 1
                        else:
                            stats["deactivated_edges"] += 1
                except Exception as e_err:
                    logger.debug(f"[GRAPH_STORE] Reconciliation edge update skipped: {e_err}")

                # 4. Deactivate nodes without active sources
                try:
                    cur.execute(
                        """
                        SELECT n.id, n.source_doc_ids
                        FROM kg_nodes n
                        WHERE n.tenant_id = %s;
                        """,
                        (tenant_id,),
                    )
                    for row in cur.fetchall():
                        n_id, doc_ids = str(row[0]), row[1] or []
                        active_docs_for_node = [d for d in doc_ids if d in active_doc_versions]
                        is_active = len(active_docs_for_node) > 0
                        cur.execute(
                            """
                            UPDATE kg_nodes
                            SET is_active = %s,
                                updated_at = CURRENT_TIMESTAMP
                            WHERE id = %s;
                            """,
                            (is_active, n_id),
                        )
                        if is_active:
                            stats["active_nodes"] += 1
                        else:
                            stats["deactivated_nodes"] += 1
                except Exception as n_err:
                    logger.debug(f"[GRAPH_STORE] Reconciliation node update skipped: {n_err}")

            conn.commit()
            return stats
        except Exception as err:
            conn.rollback()
            logger.warning(f"[GRAPH_STORE] Reconciliation error: {err}")
            return stats
        finally:
            reset_connection_tenant_context(conn)
            conn.close()

    def set_document_graph_active(
        self,
        tenant_id: str,
        doc_id: str,
        is_active: bool,
    ) -> Dict[str, Any]:
        """
        Activates or deactivates graph facts and evidence for a specific document.
        Cascades active status to edges and nodes corroborated by this document.
        """
        conn = self._get_conn(tenant_id=tenant_id)
        try:
            with conn.cursor() as cur:
                # 1. Update edge and node evidence
                cur.execute(
                    """
                    UPDATE kg_edge_evidence
                    SET is_active = %s
                    WHERE tenant_id = %s AND doc_id = %s;
                    """,
                    (is_active, tenant_id, doc_id),
                )
                ev_updated = cur.rowcount

                cur.execute(
                    """
                    UPDATE kg_node_evidence
                    SET is_active = %s
                    WHERE tenant_id = %s AND doc_id = %s;
                    """,
                    (is_active, tenant_id, doc_id),
                )
                node_ev_updated = cur.rowcount

                # 2. Recalculate edge active counts
                cur.execute(
                    """
                    UPDATE kg_edges e
                    SET active_evidence_count = COALESCE(ev_counts.cnt, 0),
                        is_active = (COALESCE(ev_counts.cnt, 0) > 0),
                        updated_at = CURRENT_TIMESTAMP
                    FROM (
                        SELECT edge_id, COUNT(*) as cnt
                        FROM kg_edge_evidence
                        WHERE tenant_id = %s AND is_active = TRUE
                        GROUP BY edge_id
                    ) ev_counts
                    WHERE e.id = ev_counts.edge_id AND e.tenant_id = %s;
                    """,
                    (tenant_id, tenant_id),
                )

                # Set edges with zero active evidence to inactive
                cur.execute(
                    """
                    UPDATE kg_edges
                    SET is_active = FALSE,
                        active_evidence_count = 0,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE tenant_id = %s
                      AND id NOT IN (
                          SELECT DISTINCT edge_id
                          FROM kg_edge_evidence
                          WHERE tenant_id = %s AND is_active = TRUE
                      );
                    """,
                    (tenant_id, tenant_id),
                )

            conn.commit()
            return {
                "tenant_id": tenant_id,
                "doc_id": doc_id,
                "is_active": is_active,
                "edge_evidence_updated": ev_updated,
                "node_evidence_updated": node_ev_updated,
            }
        except Exception as e:
            conn.rollback()
            logger.warning(f"[GRAPH_STORE] set_document_graph_active failed: {e}")
            return {"error": str(e)}
        finally:
            reset_connection_tenant_context(conn)
            conn.close()

    def purge_document_graph_evidence(
        self,
        tenant_id: str,
        doc_id: str,
    ) -> Dict[str, Any]:
        """
        Permanently purges all graph evidence records for doc_id, cleans up orphan edges and nodes.
        """
        conn = self._get_conn(tenant_id=tenant_id)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM kg_edge_evidence WHERE tenant_id = %s AND doc_id = %s;",
                    (tenant_id, doc_id),
                )
                del_ev = cur.rowcount

                cur.execute(
                    "DELETE FROM kg_node_evidence WHERE tenant_id = %s AND doc_id = %s;",
                    (tenant_id, doc_id),
                )
                del_nev = cur.rowcount

                # Clean nodes
                cur.execute(
                    """
                    UPDATE kg_nodes
                    SET source_doc_ids = (
                        SELECT COALESCE(jsonb_agg(elem), '[]'::jsonb)
                        FROM jsonb_array_elements_text(source_doc_ids) elem
                        WHERE elem != %s
                    ),
                    updated_at = CURRENT_TIMESTAMP
                    WHERE tenant_id = %s AND source_doc_ids ? %s;
                    """,
                    (doc_id, tenant_id, doc_id),
                )

                # Delete edges that were only tied to this document and have 0 evidence
                cur.execute(
                    """
                    DELETE FROM kg_edges
                    WHERE tenant_id = %s
                      AND source_doc_id = %s
                      AND id NOT IN (
                          SELECT DISTINCT edge_id FROM kg_edge_evidence WHERE tenant_id = %s
                      );
                    """,
                    (tenant_id, doc_id, tenant_id),
                )
                del_edges = cur.rowcount

            conn.commit()
            return {
                "tenant_id": tenant_id,
                "doc_id": doc_id,
                "deleted_edge_evidence": del_ev,
                "deleted_node_evidence": del_nev,
                "deleted_edges": del_edges,
            }
        except Exception as e:
            conn.rollback()
            logger.warning(f"[GRAPH_STORE] purge_document_graph_evidence failed: {e}")
            return {"error": str(e)}
        finally:
            reset_connection_tenant_context(conn)
            conn.close()

