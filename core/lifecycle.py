"""
Core Document Lifecycle State Machine and Transition Guard.

Defines the 7 mandated states for tenant documents in enterprise RAG:
  1. uploading:   Raw artifact uploaded/streamed, waiting for pipeline processing.
  2. processing:  Parsing, chunking, graph extraction, and embeddings generation in progress.
  3. active:      Fully indexed, corroborated, and strictly retrievable.
  4. inactive:    Deactivated by operator/admin; retained but excluded from retrieval.
  5. quarantined: Flagged for security, exploit, prompt injection, or integrity failures; isolated from retrieval.
  6. failed:      Pipeline or database storage failed; staged data discarded or retained for triage.
  7. deleted:     Soft-deleted with retention window before irreversible purge; excluded from retrieval.

Strict Invariant:
Documents are retrievable ONLY when in state 'active'. All other states MUST be excluded
from dense vector search, sparse FTS, graph traversal, and context window expansion.
"""

from enum import Enum
from typing import Dict, Optional, Set, Union


class DocumentState(str, Enum):
    """Explicit lifecycle states for tenant documents."""
    UPLOADING = "uploading"
    PROCESSING = "processing"
    ACTIVE = "active"
    INACTIVE = "inactive"
    QUARANTINED = "quarantined"
    FAILED = "failed"
    DELETED = "deleted"


# Mapping from legacy strings to standardized DocumentState
_LEGACY_STATE_MAP: Dict[str, DocumentState] = {
    "staged": DocumentState.PROCESSING,
    "superseded": DocumentState.INACTIVE,
    "pending": DocumentState.UPLOADING,
}


def normalize_document_state(state_input: Union[str, DocumentState]) -> DocumentState:
    """
    Normalizes a state string or DocumentState enum value, mapping legacy aliases.
    Raises ValueError on unknown states.
    """
    if isinstance(state_input, DocumentState):
        return state_input

    clean = str(state_input or "").strip().lower()
    if clean in _LEGACY_STATE_MAP:
        return _LEGACY_STATE_MAP[clean]

    for s in DocumentState:
        if s.value == clean:
            return s

    raise ValueError(
        f"Invalid document state '{state_input}'. Allowed states: {[s.value for s in DocumentState]}"
    )


class InvalidStateTransitionError(ValueError):
    """Raised when an illegal lifecycle state transition is attempted."""
    def __init__(self, from_state: DocumentState, to_state: DocumentState, message: Optional[str] = None):
        msg = message or f"Illegal state transition from '{from_state.value}' to '{to_state.value}'."
        super().__init__(msg)
        self.from_state = from_state
        self.to_state = to_state


# Explicit state transition graph
ALLOWED_TRANSITIONS: Dict[DocumentState, Set[DocumentState]] = {
    DocumentState.UPLOADING: {
        DocumentState.PROCESSING,
        DocumentState.FAILED,
        DocumentState.QUARANTINED,
        DocumentState.DELETED,
    },
    DocumentState.PROCESSING: {
        DocumentState.ACTIVE,
        DocumentState.FAILED,
        DocumentState.QUARANTINED,
        DocumentState.DELETED,
    },
    DocumentState.ACTIVE: {
        DocumentState.INACTIVE,
        DocumentState.QUARANTINED,
        DocumentState.DELETED,
        DocumentState.PROCESSING,  # Re-ingestion / updating
    },
    DocumentState.INACTIVE: {
        DocumentState.ACTIVE,       # Re-activation
        DocumentState.QUARANTINED,
        DocumentState.DELETED,
        DocumentState.PROCESSING,  # Re-ingestion
    },
    DocumentState.QUARANTINED: {
        DocumentState.INACTIVE,     # Released from quarantine after audit
        DocumentState.DELETED,      # Discarded
        DocumentState.PROCESSING,  # Reprocessed under sanitized rules
    },
    DocumentState.FAILED: {
        DocumentState.PROCESSING,  # Retry
        DocumentState.DELETED,      # Cleanup
    },
    DocumentState.DELETED: {
        DocumentState.ACTIVE,       # Restoration within retention period
        DocumentState.INACTIVE,     # Restored into inactive state
    },
}


def validate_state_transition(
    from_state: Union[str, DocumentState],
    to_state: Union[str, DocumentState],
    allow_same: bool = True,
) -> DocumentState:
    """
    Validates that transition from `from_state` to `to_state` is legal.
    Returns the normalized destination `DocumentState`.
    Raises `InvalidStateTransitionError` if the transition is prohibited.
    """
    src = normalize_document_state(from_state)
    dst = normalize_document_state(to_state)

    if src == dst:
        if allow_same:
            return dst
        raise InvalidStateTransitionError(src, dst, f"Document is already in '{dst.value}' state.")

    allowed_targets = ALLOWED_TRANSITIONS.get(src, set())
    if dst not in allowed_targets:
        allowed_names = [s.value for s in allowed_targets]
        raise InvalidStateTransitionError(
            src,
            dst,
            f"Cannot transition document from '{src.value}' to '{dst.value}'. Allowed transitions from '{src.value}': {allowed_names}",
        )

    return dst


def is_retrievable_state(state: Union[str, DocumentState]) -> bool:
    """
    Core security rule: Documents are retrievable strictly when in 'active' state.
    Returns False for uploading, processing, inactive, quarantined, failed, and deleted.
    """
    try:
        norm = normalize_document_state(state)
        return norm == DocumentState.ACTIVE
    except ValueError:
        return False
