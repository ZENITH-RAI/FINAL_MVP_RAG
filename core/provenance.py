"""
Core Document & Corpus Provenance Tracking Module.

Provides deterministic content hashing, version identification, ingestion run tracking,
and tenant corpus state computation for strict auditability and re-ingestion correctness.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
from typing import Any, Dict, List, Optional, Tuple, Union
import uuid


def compute_content_hash(content: Union[str, bytes]) -> str:
    """
    Computes a deterministic SHA-256 hex digest of raw or parsed document content.
    """
    if isinstance(content, str):
        content_bytes = content.encode("utf-8")
    elif isinstance(content, (bytes, bytearray)):
        content_bytes = bytes(content)
    else:
        raise TypeError(f"Expected str or bytes for content hashing, got {type(content).__name__}")

    return hashlib.sha256(content_bytes).hexdigest()


def generate_version_id(content_hash: str, run_id: Optional[str] = None) -> str:
    """
    Generates a human-readable, stable document version ID.
    Format: v_<content_hash[:12]>[_<run_id[:8]>]
    """
    clean_hash = content_hash.strip().lower()
    if run_id:
        clean_run = run_id.replace("run_", "")[:8]
        return f"v_{clean_hash[:12]}_{clean_run}"
    return f"v_{clean_hash[:16]}"


def generate_run_id() -> str:
    """Generates a globally unique ingestion run identifier."""
    return f"run_{uuid.uuid4().hex[:12]}"


def compute_corpus_version(doc_version_pairs: List[Tuple[str, str]]) -> str:
    """
    Computes a deterministic SHA-256 fingerprint representing a tenant's entire active corpus.
    Sorts all active (doc_id, version_id) pairs to ensure invariance to query ordering.
    """
    if not doc_version_pairs:
        return "corpus_empty_000000000000"

    sorted_pairs = sorted(doc_version_pairs, key=lambda x: (x[0], x[1]))
    serialized = ";".join(f"{doc}:{ver}" for doc, ver in sorted_pairs)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return f"corpus_{digest[:16]}"


from .lifecycle import DocumentState, normalize_document_state


@dataclass
class DocumentVersionRecord:
    """
    Complete lifecycle tracking record for a specific document version.
    """
    tenant_id: str
    doc_id: str
    version_id: str
    content_hash: str
    source_filename: str
    ingestion_run_id: str
    parser_version: str = "docling_pymupdf_v1.0"
    chunker_version: str = "semantic_ast_v1.0"
    embedding_model: str = "models/gemini-embedding-001"
    embedding_dimension: int = 768
    chunk_count: int = 0
    state: str = DocumentState.PROCESSING.value
    metadata: Dict[str, Any] = field(default_factory=dict)
    deleted_at: Optional[str] = None
    deleted_by: Optional[str] = None
    retention_until: Optional[str] = None
    quarantined_at: Optional[str] = None
    quarantine_reason: Optional[str] = None
    activated_at: Optional[str] = None
    deactivated_at: Optional[str] = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def document_state(self) -> DocumentState:
        return normalize_document_state(self.state)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentVersionRecord":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

