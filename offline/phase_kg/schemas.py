"""
Data schemas for Evidence-Backed Knowledge Graph extraction, storage, and retrieval.
"""

import math
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from .entity_resolution import canonicalize_entity_name


def validate_evidence_excerpt(
    chunk_text: str,
    excerpt: str,
    min_length: int = 5,
) -> Tuple[bool, str]:
    """
    Validates that a supporting source excerpt is present verbatim within the chunk text.
    
    Returns:
        (is_valid, failure_reason)
    """
    if not excerpt or not isinstance(excerpt, str):
        return False, "missing_or_empty_excerpt"

    cleaned_excerpt = excerpt.strip()
    if len(cleaned_excerpt) < min_length:
        return False, f"excerpt_too_short: length={len(cleaned_excerpt)} < {min_length}"

    if not chunk_text or not isinstance(chunk_text, str):
        return False, "source_chunk_empty"

    # 1. Exact substring match
    if cleaned_excerpt in chunk_text:
        return True, ""

    # 2. Case-insensitive substring match
    if cleaned_excerpt.lower() in chunk_text.lower():
        return True, ""

    # 3. Whitespace-normalized match (handles newlines / multi-spaces in PDF extraction)
    norm_chunk = re.sub(r"\s+", " ", chunk_text).strip().lower()
    norm_excerpt = re.sub(r"\s+", " ", cleaned_excerpt).strip().lower()
    if norm_excerpt in norm_chunk:
        return True, ""

    return False, "excerpt_not_found_in_chunk_text"


class EvidenceRecord(BaseModel):
    """
    Immutable source-evidence record tying an extracted graph fact
    directly to an authoritative document passage.
    """
    evidence_id: str = Field(default_factory=lambda: f"ev_{uuid.uuid4().hex[:12]}")
    tenant_id: str = Field(..., description="Partition tenant identifier")
    doc_id: str = Field(..., description="Originating document identifier")
    version_id: str = Field(default="v1", description="Corpus document version ID")
    chunk_id: str = Field(..., description="Originating chunk identifier")
    page: Optional[int] = Field(default=None, description="Page number if available")
    section: Optional[str] = Field(default=None, description="Section heading if available")
    evidence_excerpt: str = Field(..., description="Exact verbatim text excerpt supporting the fact")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Calibrated confidence score")
    extraction_model: Optional[str] = Field(default=None, description="LLM/extraction model name")
    prompt_version: Optional[str] = Field(default="kg_extract_v2", description="Prompt template version")
    extraction_timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="UTC timestamp of extraction",
    )
    is_active: bool = Field(default=True, description="False if superseded or document deactivated")


def calculate_relationship_confidence(
    evidence_records: List[EvidenceRecord],
) -> Tuple[float, int]:
    """
    Calculates explainable relationship confidence from active evidence records.
    
    Formula:
        C = min(1.0, mean(confidences) * (1.0 + 0.15 * log2(N_active)))
        + 0.05 bonus if corroborated across distinct document IDs.
    
    Returns:
        (calibrated_confidence, active_evidence_count)
    """
    active = [e for e in evidence_records if e.is_active and e.confidence > 0.0]
    n_active = len(active)
    if n_active == 0:
        return 0.0, 0

    mean_conf = sum(e.confidence for e in active) / n_active
    boost = 1.0 + 0.15 * math.log2(n_active)
    score = mean_conf * boost

    # Distinct document corroboration bonus
    distinct_docs = len({e.doc_id for e in active})
    if distinct_docs > 1:
        score += 0.05

    calibrated = min(1.0, max(0.0, score))
    return round(calibrated, 4), n_active


class EntityNode(BaseModel):
    """Represents a discrete canonical knowledge entity (Node)."""
    entity_name: str = Field(..., description="Name of the entity, e.g. 'Jane Thorne'")
    canonical_name: Optional[str] = Field(default=None, description="Standardized canonical display name")
    canonical_key: Optional[str] = Field(default=None, description="Case-folded comparison key")
    entity_type: str = Field(default="CONCEPT", description="Entity category: PERSON, ORGANIZATION, CONCEPT, SYSTEM, etc.")
    description: Optional[str] = Field(default=None, description="Context or definition of entity")
    aliases: List[str] = Field(default_factory=list, description="Known surface aliases")
    evidence: List[EvidenceRecord] = Field(default_factory=list, description="Source evidence citations")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Calibrated confidence")
    is_quarantined: bool = Field(default=False, description="True if evidence validation failed")
    quarantine_reason: Optional[str] = Field(default=None, description="Explanation if quarantined")

    # Backwards compatibility attributes
    source_chunk_id: Optional[str] = Field(default=None, description="Primary chunk ID")
    source_doc_id: Optional[str] = Field(default=None, description="Primary document ID")

    def model_post_init(self, __context: Any) -> None:
        if not self.canonical_name or not self.canonical_key:
            disp, key = canonicalize_entity_name(self.entity_name, self.entity_type)
            self.canonical_name = disp
            self.canonical_key = key


class RelationshipEdge(BaseModel):
    """Represents a directed relationship between two entities (Edge)."""
    source_entity: str = Field(..., description="Origin entity name")
    target_entity: str = Field(..., description="Target entity name")
    source_canonical_key: Optional[str] = Field(default=None, description="Canonical key for origin")
    target_canonical_key: Optional[str] = Field(default=None, description="Canonical key for target")
    relation_type: str = Field(..., description="Upper-snake-case relation type, e.g. MANAGES, OFFICER_OF")
    description: Optional[str] = Field(default=None, description="Contextual explanation")
    weight: float = Field(default=1.0, description="Edge weight / calibrated confidence")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Calibrated confidence score")
    evidence: List[EvidenceRecord] = Field(default_factory=list, description="Source evidence records")
    is_quarantined: bool = Field(default=False, description="True if evidence validation failed")
    quarantine_reason: Optional[str] = Field(default=None, description="Explanation if quarantined")

    # Backwards compatibility attributes
    source_chunk_id: Optional[str] = Field(default=None, description="Originating chunk ID")
    source_doc_id: Optional[str] = Field(default=None, description="Originating document ID")

    def model_post_init(self, __context: Any) -> None:
        if not self.source_canonical_key:
            _, self.source_canonical_key = canonicalize_entity_name(self.source_entity)
        if not self.target_canonical_key:
            _, self.target_canonical_key = canonicalize_entity_name(self.target_entity)


class ChunkGraphExtraction(BaseModel):
    """Result of extracting knowledge graph triples from a single chunk."""
    entities: List[EntityNode] = Field(default_factory=list, description="Validated entities")
    relationships: List[RelationshipEdge] = Field(default_factory=list, description="Validated relationships")
    quarantined_entities: List[EntityNode] = Field(default_factory=list, description="Quarantined entities")
    quarantined_relationships: List[RelationshipEdge] = Field(default_factory=list, description="Quarantined relationships")
    validation_summary: Dict[str, Any] = Field(default_factory=dict, description="Summary counts")


class DocumentGraphBundle(BaseModel):
    """Aggregated knowledge graph for an entire document."""
    doc_id: str
    tenant_id: str
    version_id: str = Field(default="v1", description="Corpus document version ID")
    nodes: List[EntityNode] = Field(default_factory=list, description="Validated nodes")
    edges: List[RelationshipEdge] = Field(default_factory=list, description="Validated edges")
    quarantined_nodes: List[EntityNode] = Field(default_factory=list, description="Quarantined nodes")
    quarantined_edges: List[RelationshipEdge] = Field(default_factory=list, description="Quarantined edges")
