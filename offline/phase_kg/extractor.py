"""
Evidence-Backed Knowledge Graph Entity and Relationship Extraction Engine.
"""

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional

import dotenv

from .config import KGExtractionConfig
from .entity_resolution import canonicalize_entity_name, get_entity_resolver
from .prompts import KG_EXTRACTION_SYSTEM_PROMPT, format_kg_extraction_prompt
from .schemas import (
    ChunkGraphExtraction,
    DocumentGraphBundle,
    EntityNode,
    EvidenceRecord,
    RelationshipEdge,
    calculate_relationship_confidence,
    validate_evidence_excerpt,
)

logger = logging.getLogger(__name__)


def _get_gemini_client(api_key: Optional[str] = None):
    """Initializes Google GenAI Client."""
    dotenv.load_dotenv()
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        logger.warning("[KG_EXTRACTOR] GEMINI_API_KEY not found in environment.")
        return None

    try:
        from google import genai
        return genai.Client(api_key=key)
    except ImportError:
        logger.warning("[KG_EXTRACTOR] 'google-genai' package is not installed.")
        return None
    except Exception as e:
        logger.warning(f"[KG_EXTRACTOR] Failed to initialize Gemini Client: {e}")
        return None


def _clean_json_fence(text: str) -> str:
    """Strips markdown code fences from JSON output."""
    cleaned = text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


_kg_quota_exhausted: bool = False

def extract_graph_from_chunk(
    chunk_text: str,
    chunk_id: str,
    doc_id: str,
    tenant_id: str = "default",
    version_id: str = "v1",
    page: Optional[int] = None,
    section: Optional[str] = None,
    config: Optional[KGExtractionConfig] = None,
    client: Optional[object] = None,
) -> ChunkGraphExtraction:
    """
    Extracts entities and relationships from a single chunk of text with evidence validation.
    Quarantines or rejects facts that lack valid, verbatim supporting excerpts in the chunk.
    """
    global _kg_quota_exhausted
    cfg = config or KGExtractionConfig()
    cli = client or _get_gemini_client(cfg.api_key)

    if not cli or not chunk_text.strip() or _kg_quota_exhausted:
        return ChunkGraphExtraction(
            entities=[],
            relationships=[],
            quarantined_entities=[],
            quarantined_relationships=[],
            validation_summary={"total_extracted": 0, "validated": 0, "quarantined": 0},
        )

    prompt = format_kg_extraction_prompt(chunk_text, doc_id=doc_id)
    resolver = get_entity_resolver()

    for attempt in range(1, cfg.max_retries + 1):
        try:
            from google.genai import types

            model_to_use = cfg.model_name
            try:
                response = cli.models.generate_content(
                    model=model_to_use,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=KG_EXTRACTION_SYSTEM_PROMPT,
                        temperature=cfg.temperature,
                        response_mime_type="application/json",
                    ),
                )
            except Exception as model_err:
                err_s = str(model_err)
                if any(k in err_s for k in ("404", "429", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE")) and getattr(cfg, "fallback_model_name", None):
                    try:
                        response = cli.models.generate_content(
                            model=cfg.fallback_model_name,
                            contents=prompt,
                            config=types.GenerateContentConfig(
                                system_instruction=KG_EXTRACTION_SYSTEM_PROMPT,
                                temperature=cfg.temperature,
                                response_mime_type="application/json",
                            ),
                        )
                        model_to_use = cfg.fallback_model_name
                    except Exception as fb_err:
                        if any(k in str(fb_err) for k in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "504")):
                            _kg_quota_exhausted = True
                            logger.info("[KG_EXTRACTOR] Quota exhausted or service unavailable; skipping remaining chunks.")
                            return ChunkGraphExtraction(entities=[], relationships=[])
                        raise fb_err
                elif any(k in err_s for k in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "504")):
                    _kg_quota_exhausted = True
                    logger.info("[KG_EXTRACTOR] Quota exhausted or service unavailable; skipping remaining chunks.")
                    return ChunkGraphExtraction(entities=[], relationships=[])
                else:
                    raise model_err

            raw_text = response.text or "{}"
            cleaned = _clean_json_fence(raw_text)
            data = json.loads(cleaned)

            raw_entities = data.get("entities", [])
            raw_relations = data.get("relationships", [])

            valid_nodes: List[EntityNode] = []
            quarantined_nodes: List[EntityNode] = []

            # 1. Process & Validate Entities
            for e in raw_entities[: cfg.max_entities_per_chunk]:
                name = str(e.get("entity_name", "")).strip()
                if not name:
                    continue
                etype = str(e.get("entity_type", "CONCEPT")).strip().upper()
                desc = str(e.get("description", "")).strip() or None
                excerpt = str(e.get("evidence_excerpt", "")).strip()
                try:
                    conf = float(e.get("confidence", 0.9))
                except (ValueError, TypeError):
                    conf = 0.9
                conf = max(0.0, min(1.0, conf))

                disp_name, c_key, _ = resolver.resolve(tenant_id, name, entity_type=etype)

                # Validate evidence excerpt against chunk text
                # Fallback: if no excerpt was produced, try finding the entity name itself
                if not excerpt and name.lower() in chunk_text.lower():
                    excerpt = name

                is_valid, reason = validate_evidence_excerpt(chunk_text, excerpt)

                if is_valid:
                    ev_rec = EvidenceRecord(
                        tenant_id=tenant_id,
                        doc_id=doc_id,
                        version_id=version_id,
                        chunk_id=chunk_id,
                        page=page,
                        section=section,
                        evidence_excerpt=excerpt,
                        confidence=conf,
                        extraction_model=model_to_use,
                    )
                    valid_nodes.append(
                        EntityNode(
                            entity_name=disp_name,
                            canonical_name=disp_name,
                            canonical_key=c_key,
                            entity_type=etype,
                            description=desc,
                            evidence=[ev_rec],
                            confidence=conf,
                            source_chunk_id=chunk_id,
                            source_doc_id=doc_id,
                        )
                    )
                else:
                    quarantined_nodes.append(
                        EntityNode(
                            entity_name=disp_name,
                            canonical_name=disp_name,
                            canonical_key=c_key,
                            entity_type=etype,
                            description=desc,
                            confidence=0.0,
                            is_quarantined=True,
                            quarantine_reason=f"unsupported_entity_evidence: {reason}",
                            source_chunk_id=chunk_id,
                            source_doc_id=doc_id,
                        )
                    )

            # 2. Process & Validate Relationships
            valid_edges: List[RelationshipEdge] = []
            quarantined_edges: List[RelationshipEdge] = []

            for r in raw_relations[: cfg.max_relations_per_chunk]:
                s = str(r.get("source_entity", "")).strip()
                t = str(r.get("target_entity", "")).strip()
                rel = str(r.get("relation_type", "RELATES_TO")).strip().upper().replace(" ", "_")
                desc = str(r.get("description", "")).strip() or None
                excerpt = str(r.get("evidence_excerpt", "")).strip()
                try:
                    conf = float(r.get("confidence", 0.9))
                except (ValueError, TypeError):
                    conf = 0.9
                conf = max(0.0, min(1.0, conf))

                if not s or not t or s.lower() == t.lower():
                    continue

                disp_s, key_s, _ = resolver.resolve(tenant_id, s)
                disp_t, key_t, _ = resolver.resolve(tenant_id, t)

                # Validate evidence excerpt against chunk text
                is_valid, reason = validate_evidence_excerpt(chunk_text, excerpt)

                if is_valid:
                    ev_rec = EvidenceRecord(
                        tenant_id=tenant_id,
                        doc_id=doc_id,
                        version_id=version_id,
                        chunk_id=chunk_id,
                        page=page,
                        section=section,
                        evidence_excerpt=excerpt,
                        confidence=conf,
                        extraction_model=model_to_use,
                    )
                    valid_edges.append(
                        RelationshipEdge(
                            source_entity=disp_s,
                            target_entity=disp_t,
                            source_canonical_key=key_s,
                            target_canonical_key=key_t,
                            relation_type=rel,
                            description=desc,
                            weight=conf,
                            confidence=conf,
                            evidence=[ev_rec],
                            source_chunk_id=chunk_id,
                            source_doc_id=doc_id,
                        )
                    )
                else:
                    quarantined_edges.append(
                        RelationshipEdge(
                            source_entity=disp_s,
                            target_entity=disp_t,
                            source_canonical_key=key_s,
                            target_canonical_key=key_t,
                            relation_type=rel,
                            description=desc,
                            weight=0.0,
                            confidence=0.0,
                            is_quarantined=True,
                            quarantine_reason=f"unsupported_relationship_evidence: {reason}",
                            source_chunk_id=chunk_id,
                            source_doc_id=doc_id,
                        )
                    )

            total_ext = len(raw_entities) + len(raw_relations)
            total_val = len(valid_nodes) + len(valid_edges)
            total_quar = len(quarantined_nodes) + len(quarantined_edges)

            return ChunkGraphExtraction(
                entities=valid_nodes,
                relationships=valid_edges,
                quarantined_entities=quarantined_nodes,
                quarantined_relationships=quarantined_edges,
                validation_summary={
                    "total_extracted": total_ext,
                    "validated": total_val,
                    "quarantined": total_quar,
                    "validity_rate": round(total_val / max(1, total_ext), 4),
                },
            )

        except Exception as err:
            logger.warning(f"[KG_EXTRACTOR] Attempt {attempt} failed on chunk {chunk_id}: {err}")
            if attempt < cfg.max_retries:
                time.sleep(cfg.retry_delay * attempt)
            else:
                return ChunkGraphExtraction(entities=[], relationships=[])

    return ChunkGraphExtraction(entities=[], relationships=[])


def extract_graph_from_chunks(
    chunks: List[Any],
    doc_id: str,
    tenant_id: str,
    version_id: str = "v1",
    config: Optional[KGExtractionConfig] = None,
) -> DocumentGraphBundle:
    """
    Extracts, merges, and deduplicates knowledge graph for an entire document.
    chunks can be a list of raw strings or enriched chunk dicts.
    Accumulates evidence citations across all chunks.
    """
    cfg = config or KGExtractionConfig()
    cli = _get_gemini_client(cfg.api_key)

    all_nodes_map: Dict[str, EntityNode] = {}
    all_edges_map: Dict[str, RelationshipEdge] = {}
    quarantined_nodes: List[EntityNode] = []
    quarantined_edges: List[RelationshipEdge] = []

    for idx, c in enumerate(chunks):
        if isinstance(c, dict):
            chunk_id = c.get("chunk_id", f"chunk_{idx:04d}")
            text = c.get("text", "")
            page = c.get("page")
            section = c.get("section")
            v_id = c.get("version_id", version_id)
        else:
            chunk_id = f"chunk_{idx:04d}"
            text = str(c)
            page = None
            section = None
            v_id = version_id

        if not text.strip():
            continue

        result = extract_graph_from_chunk(
            chunk_text=text,
            chunk_id=chunk_id,
            doc_id=doc_id,
            tenant_id=tenant_id,
            version_id=v_id,
            page=page,
            section=section,
            config=cfg,
            client=cli,
        )

        quarantined_nodes.extend(result.quarantined_entities)
        quarantined_edges.extend(result.quarantined_relationships)

        # Merge nodes
        for node in result.entities:
            key = node.canonical_key or node.entity_name.lower().strip()
            if key not in all_nodes_map:
                all_nodes_map[key] = node
            else:
                existing = all_nodes_map[key]
                if not existing.description and node.description:
                    existing.description = node.description
                # Accumulate evidence
                existing.evidence.extend(node.evidence)
                # Recalculate confidence
                conf, _ = calculate_relationship_confidence(existing.evidence)
                existing.confidence = conf

        # Merge edges
        for edge in result.relationships:
            edge_key = f"{edge.source_canonical_key or edge.source_entity.lower()}||{edge.target_canonical_key or edge.target_entity.lower()}||{edge.relation_type}"
            if edge_key not in all_edges_map:
                all_edges_map[edge_key] = edge
            else:
                existing = all_edges_map[edge_key]
                existing.evidence.extend(edge.evidence)
                # Recalculate calibrated confidence from all accumulated evidence
                calibrated_conf, _ = calculate_relationship_confidence(existing.evidence)
                existing.confidence = calibrated_conf
                existing.weight = calibrated_conf

        if cfg.rate_limit_delay > 0:
            time.sleep(cfg.rate_limit_delay)

    return DocumentGraphBundle(
        doc_id=doc_id,
        tenant_id=tenant_id,
        version_id=version_id,
        nodes=list(all_nodes_map.values()),
        edges=list(all_edges_map.values()),
        quarantined_nodes=quarantined_nodes,
        quarantined_edges=quarantined_edges,
    )
