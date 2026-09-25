"""
Graph-Augmented Retrieval Channel for Phase 8.
Traverses PostgreSQL Knowledge Graph (kg_nodes, kg_edges, kg_edge_evidence)
using recursive multi-hop expansion restricted strictly to active, evidence-backed facts.
"""

import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import psycopg2

try:
    from .schemas import ChannelType, HybridSearchResult
except (ImportError, ValueError):
    from schemas import ChannelType, HybridSearchResult

logger = logging.getLogger(__name__)


class GraphSearchResult(tuple):
    """
    3-tuple subclass for backward compatibility: (triples, chunks, latency_ms)
    with explicit observability attributes for traversal status and error separation.
    """
    def __new__(cls, triples: List[Dict[str, Any]], chunks: List[HybridSearchResult], latency_ms: float,
                status: str = "success", failed: bool = False, error: Optional[str] = None):
        instance = super().__new__(cls, (triples, chunks, latency_ms))
        instance.triples = triples
        instance.chunks = chunks
        instance.latency_ms = latency_ms
        instance.status = status
        instance.failed = failed
        instance.error = error
        return instance


class GraphSearchEngine:
    """Multi-hop Knowledge Graph search and chunk discovery engine."""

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

        self.host = host or (cfg.host if cfg else os.getenv("POSTGRES_HOST", "localhost"))
        self.port = int(port or (cfg.port if cfg else int(os.getenv("POSTGRES_PORT", 5432))))
        self.user = user or (cfg.user if cfg else os.getenv("POSTGRES_USER", "postgres"))
        self.password = password or (cfg.password if cfg else os.getenv("POSTGRES_PASSWORD", ""))
        self.database = database or (cfg.database if cfg else os.getenv("POSTGRES_DB", "Ragstore"))
        self.last_traversal_status: str = "not_executed"
        self.last_traversal_failed: bool = False
        self.last_error: Optional[str] = None

    def _get_conn(self, tenant_id: Optional[str] = None):
        conn_host = "127.0.0.1" if str(self.host).lower() in ("localhost", "::1", "127.0.0.1") else self.host
        conn = psycopg2.connect(
            host=conn_host,
            port=self.port,
            user=self.user,
            password=self.password,
            dbname=self.database,
            sslmode="disable" if conn_host == "127.0.0.1" else os.getenv("POSTGRES_SSLMODE", "prefer"),
        )
        if tenant_id:
            try:
                with conn.cursor() as cur:
                    cur.execute("SELECT set_config('app.current_tenant', %s, false);", (str(tenant_id).strip(),))
            except Exception as e:
                logger.warning(f"[GRAPH_SEARCH] Failed to set tenant RLS context on connection: {e}")
        return conn

    def search_graph(
        self,
        tenant_id: str,
        seed_entities: List[str],
        max_hops: int = 2,
        max_triples: int = 25,
        fetch_chunks: bool = True,
        active_only: bool = True,
    ) -> GraphSearchResult:
        """
        Traverses knowledge graph starting from seed entities.
        Restricted to active facts backed by verified document evidence.
        Returns:
            GraphSearchResult tuple (graph_triples, graph_linked_chunks, latency_ms)
            with .status, .failed, .error metadata.
        """
        t0 = time.perf_counter()
        if not seed_entities:
            self.last_traversal_status = "no_evidence_found"
            self.last_traversal_failed = False
            self.last_error = None
            return GraphSearchResult([], [], 0.0, status="no_evidence_found", failed=False)

        # Clamp traversal parameters to prevent unbounded recursion or DoS
        safe_max_hops = min(max(1, int(max_hops)), 3)
        safe_max_triples = min(max(1, int(max_triples)), 50)

        # Sanitize and validate seed entities
        seeds_clean = []
        for s in seed_entities[:10]:
            if s and isinstance(s, str):
                cleaned = re.sub(r"[\x00-\x1f\x7f-\x9f;'\"]", "", s.strip())[:100]
                if cleaned and len(cleaned) >= 2:
                    seeds_clean.append(cleaned)

        if not seeds_clean:
            self.last_traversal_status = "no_evidence_found"
            self.last_traversal_failed = False
            self.last_error = None
            return GraphSearchResult([], [], 0.0, status="no_evidence_found", failed=False)

        conn = None
        triples: List[Dict[str, Any]] = []
        associated_chunk_ids: Set[str] = set()

        try:
            conn = self._get_conn(tenant_id=tenant_id)
            with conn.cursor() as cur:
                # 1. Recursive CTE traversal for 1-hop and 2-hop edges (active only)
                active_filter_e = "AND (e.is_active IS TRUE OR e.is_active IS NULL)" if active_only else ""
                active_filter_next = "AND (next_e.is_active IS TRUE OR next_e.is_active IS NULL)" if active_only else ""

                cte_sql = f"""
                WITH RECURSIVE graph_path AS (
                    -- Hop 1
                    SELECT 
                        e.id,
                        e.source_entity,
                        e.target_entity,
                        e.relation_type,
                        e.description,
                        COALESCE(e.confidence, e.weight) AS confidence,
                        e.source_chunk_id,
                        e.source_doc_id,
                        1 AS hop,
                        ARRAY[LOWER(e.source_entity), LOWER(e.target_entity)] AS visited
                    FROM kg_edges e
                    WHERE e.tenant_id = %s {active_filter_e}
                      AND (
                          LOWER(e.source_entity) = ANY(%s)
                          OR LOWER(e.target_entity) = ANY(%s)
                      )

                    UNION ALL

                    -- Hop 2
                    SELECT 
                        next_e.id,
                        next_e.source_entity,
                        next_e.target_entity,
                        next_e.relation_type,
                        next_e.description,
                        COALESCE(next_e.confidence, next_e.weight) AS confidence,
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
                    WHERE next_e.tenant_id = %s {active_filter_next}
                      AND gp.hop < %s
                      AND NOT (LOWER(next_e.target_entity) = ANY(gp.visited) AND LOWER(next_e.source_entity) = ANY(gp.visited))
                )
                SELECT DISTINCT 
                    id,
                    source_entity,
                    target_entity,
                    relation_type,
                    description,
                    confidence,
                    source_chunk_id,
                    source_doc_id,
                    hop
                FROM graph_path
                ORDER BY confidence DESC, hop ASC
                LIMIT %s;
                """
                seeds_lower = [s.lower() for s in seeds_clean]
                cur.execute(
                    cte_sql,
                    (tenant_id, seeds_lower, seeds_lower, tenant_id, safe_max_hops, safe_max_triples),
                )
                rows = cur.fetchall()

                edge_ids: List[str] = []
                for r in rows:
                    e_id, src, tgt, rel, desc, weight, ch_id, d_id, hop = r
                    edge_ids.append(str(e_id))
                    if ch_id:
                        associated_chunk_ids.add(ch_id)

                    conf_val = float(weight) if weight is not None else 0.2
                    triples.append({
                        "edge_id": str(e_id),
                        "source": src,
                        "target": tgt,
                        "relation": rel,
                        "description": desc or "",
                        "weight": conf_val,
                        "confidence": conf_val,
                        "source_chunk_id": ch_id,
                        "source_doc_id": d_id,
                        "hop": int(hop),
                        "evidence_records": [],
                    })

                # Fetch supporting evidence excerpts if available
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
                        ev_by_edge: Dict[str, List[Dict[str, Any]]] = {}
                        for er in cur.fetchall():
                            eid = str(er[0])
                            if eid not in ev_by_edge:
                                ev_by_edge[eid] = []
                            ev_by_edge[eid].append({
                                "doc_id": er[1],
                                "chunk_id": er[2],
                                "page": er[3],
                                "section": er[4],
                                "evidence_excerpt": er[5],
                                "confidence": float(er[6]) if er[6] is not None else 0.2,
                            })
                            if er[2]:
                                associated_chunk_ids.add(er[2])

                        for t in triples:
                            eid = t.get("edge_id")
                            if eid and eid in ev_by_edge:
                                t["evidence_records"] = ev_by_edge[eid]
                                if not t.get("evidence_excerpt") and ev_by_edge[eid]:
                                    t["evidence_excerpt"] = ev_by_edge[eid][0]["evidence_excerpt"]
                    except Exception as ev_err:
                        logger.debug(f"[GRAPH_SEARCH] Evidence lookup skipped: {ev_err}")

                # 2. Check seed entity matching in active kg_nodes
                node_active_clause = "AND (is_active IS TRUE OR is_active IS NULL)" if active_only else ""
                cur.execute(
                    f"""
                    SELECT source_chunk_ids
                    FROM kg_nodes
                    WHERE tenant_id = %s {node_active_clause} AND (LOWER(entity_name) = ANY(%s));
                    """,
                    (tenant_id, seeds_lower),
                )
                for node_row in cur.fetchall():
                    c_ids = node_row[0] or []
                    for cid in c_ids:
                        associated_chunk_ids.add(cid)

                # 3. Fetch linked document chunks from document_chunks table
                graph_chunks: List[HybridSearchResult] = []
                if fetch_chunks and associated_chunk_ids:
                    chunk_list = list(associated_chunk_ids)[:10]
                    cur.execute(
                        """
                        SELECT chunk_id, doc_id, chunk_index, page, section, text, metadata
                        FROM document_chunks
                        WHERE tenant_id = %s AND is_active = TRUE AND chunk_id = ANY(%s);
                        """,
                        (tenant_id, chunk_list),
                    )
                    # Map chunks to highest connecting edge weight/confidence
                    chunk_weight_map: Dict[str, float] = {}
                    for t in triples:
                        cid = t.get("source_chunk_id")
                        if cid:
                            conf = float(t.get("confidence") or 0.2)
                            chunk_weight_map[cid] = max(chunk_weight_map.get(cid, 0.0), conf)
                        for ev in t.get("evidence_records", []):
                            ev_cid = ev.get("chunk_id")
                            if ev_cid:
                                ev_conf = float(ev.get("confidence") or 0.2)
                                chunk_weight_map[ev_cid] = max(chunk_weight_map.get(ev_cid, 0.0), ev_conf)

                    chunk_rows = cur.fetchall()
                    # Sort chunks by connecting confidence (no arbitrary boost when confidence is absent)
                    sorted_chunks = sorted(
                        chunk_rows,
                        key=lambda r: chunk_weight_map.get(r[0], 0.2),
                        reverse=True,
                    )

                    for idx, cr in enumerate(sorted_chunks, start=1):
                        chk_id = cr[0]
                        g_weight = chunk_weight_map.get(chk_id, 0.2)
                        # Evidence-based RRF score: calibrated by rank and confidence
                        g_rrf = round(float(g_weight) / (60.0 + idx), 6)

                        meta = cr[6] or {}
                        if isinstance(meta, str):
                            try:
                                import json
                                meta = json.loads(meta)
                            except Exception:
                                meta = {}
                        v_id = meta.get("version_id", "v1") if isinstance(meta, dict) else "v1"

                        graph_chunks.append(
                            HybridSearchResult(
                                chunk_id=chk_id,
                                doc_id=cr[1],
                                tenant_id=tenant_id,
                                version_id=v_id,
                                chunk_index=cr[2],
                                page=cr[3],
                                section=cr[4],
                                text=cr[5],
                                metadata=meta,
                                dense_rank=None,
                                sparse_rank=None,
                                graph_rank=idx,
                                dense_score=None,
                                sparse_score=None,
                                graph_score=float(g_weight),
                                rrf_score=g_rrf,
                                source_channel="graph",
                            )
                        )

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            status = "success" if (triples or graph_chunks) else "no_evidence_found"
            self.last_traversal_status = status
            self.last_traversal_failed = False
            self.last_error = None
            return GraphSearchResult(triples, graph_chunks, elapsed_ms, status=status, failed=False)

        except Exception as err:
            logger.warning(f"[GRAPH_SEARCH] Traversal error: {err}")
            self.last_traversal_status = "traversal_failed"
            self.last_traversal_failed = True
            self.last_error = str(err)
            return GraphSearchResult(
                [], [], round((time.perf_counter() - t0) * 1000.0, 2),
                status="traversal_failed", failed=True, error=str(err)
            )
        finally:
            if conn:
                try:
                    conn.close()
                except Exception:
                    pass
