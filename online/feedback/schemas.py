"""
Strongly typed data contracts and privacy minimization for RAG Feedback and Human Review.
"""

from datetime import datetime, timedelta, timezone
from enum import Enum
import re
import uuid
from typing import Any, Dict, List, Optional, Set
from pydantic import BaseModel, Field


# -----------------------------------------------------------------------------
# ISSUE TAXONOMY & ENUMS
# -----------------------------------------------------------------------------

class IssueType(str, Enum):
    WRONG_ANSWER = "wrong_answer"
    MISSING_EVIDENCE = "missing_evidence"
    WRONG_CITATION = "wrong_citation"
    STALE_CONTENT = "stale_content"
    POOR_RETRIEVAL = "poor_retrieval"
    POOR_MULTIHOP_REASONING = "poor_multihop_reasoning"
    REFUSAL_WHEN_ANSWER_EXISTS = "refusal_when_answer_exists"
    UNSAFE_INJECTION_BEHAVIOR = "unsafe_injection_behavior"
    LATENCY = "latency"
    OTHER = "other"


class ReviewStatus(str, Enum):
    NEW = "new"
    TRIAGED = "triaged"
    NEEDS_SOURCE_REVIEW = "needs_source_review"
    ACCEPTED_AS_EVAL_CASE = "accepted_as_eval_case"
    REJECTED = "rejected"
    FIXED = "fixed"
    VERIFIED = "verified"


class ReviewSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# Allowed state machine transitions
ALLOWED_REVIEW_TRANSITIONS: Dict[ReviewStatus, Set[ReviewStatus]] = {
    ReviewStatus.NEW: {ReviewStatus.TRIAGED, ReviewStatus.REJECTED},
    ReviewStatus.TRIAGED: {
        ReviewStatus.NEEDS_SOURCE_REVIEW,
        ReviewStatus.ACCEPTED_AS_EVAL_CASE,
        ReviewStatus.REJECTED,
    },
    ReviewStatus.NEEDS_SOURCE_REVIEW: {
        ReviewStatus.ACCEPTED_AS_EVAL_CASE,
        ReviewStatus.TRIAGED,
        ReviewStatus.REJECTED,
    },
    ReviewStatus.ACCEPTED_AS_EVAL_CASE: {ReviewStatus.FIXED, ReviewStatus.REJECTED},
    ReviewStatus.FIXED: {ReviewStatus.VERIFIED, ReviewStatus.NEEDS_SOURCE_REVIEW},
    ReviewStatus.VERIFIED: set(),  # Terminal state
    ReviewStatus.REJECTED: {ReviewStatus.TRIAGED},  # Can be reopened with new evidence
}


# -----------------------------------------------------------------------------
# PRIVACY & MINIMIZATION HELPERS
# -----------------------------------------------------------------------------

_REGEX_EMAIL = re.compile(r"[\w\.-]+@[\w\.-]+\.\w+", re.IGNORECASE)
_REGEX_SECRET = re.compile(
    r"(?i)\b((?:api[_-]?key|token|secret|password|auth)(?:\s+is|\s*[:=])\s*['\"]?[a-zA-Z0-9_\-\.]{8,}['\"]?|AIza[0-9A-Za-z-_]{30,}|sk-[a-zA-Z0-9]{20,}|bearer\s+[a-zA-Z0-9_\-\.]{15,})",
    re.IGNORECASE,
)
_REGEX_CREDIT_CARD = re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b")
_REGEX_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def sanitize_text(text: Optional[str], max_length: int = 500) -> str:
    """
    Scrubs credentials, tokens, PII, and truncates text to bounded length.
    Guarantees that raw secrets never persist in feedback records.
    """
    if not text or not isinstance(text, str):
        return ""

    cleaned = text
    cleaned = _REGEX_SECRET.sub("[REDACTED_SECRET]", cleaned)
    cleaned = _REGEX_EMAIL.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _REGEX_CREDIT_CARD.sub("[REDACTED_CARD]", cleaned)
    cleaned = _REGEX_SSN.sub("[REDACTED_SSN]", cleaned)

    cleaned = cleaned.strip()
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length] + " [TRUNCATED]"
    return cleaned


# -----------------------------------------------------------------------------
# STRUCTURED FEEDBACK CONTRACTS
# -----------------------------------------------------------------------------

class FeedbackSubmissionRequest(BaseModel):
    """Client-facing schema for submitting answer feedback."""
    request_id: str = Field(..., description="Correlation ID from pipeline response")
    rating: Optional[int] = Field(None, ge=1, le=5, description="1 (worst) to 5 (best)")
    issue_type: Optional[IssueType] = Field(None, description="Categorized failure reason")
    issue_description: Optional[str] = Field(None, description="User comments on the failure")
    user_query: Optional[str] = Field(None, description="User prompt text (will be scrubbed)")
    answer_text: Optional[str] = Field(None, description="Generated answer text (will be truncated)")
    tenant_id: Optional[str] = Field(None, description="Optional tenant override for admins")
    retrieved_evidence_ids: List[str] = Field(default_factory=list, description="Evidence / chunk IDs retrieved")
    citation_doc_ids: List[str] = Field(default_factory=list, description="Document IDs cited in answer")
    quality_state: Optional[str] = Field(None, description="Pipeline quality state (e.g. passed, failed, unverified)")
    stage_latencies: Dict[str, float] = Field(default_factory=dict, description="Execution latencies per stage")
    is_refusal: bool = Field(default=False, description="Whether the answer was an honest refusal")
    pipeline_version: Optional[str] = Field(None, description="Pipeline release version")
    model_version: Optional[str] = Field(None, description="Model identifier")
    prompt_version: Optional[str] = Field(None, description="Prompt version identifier")
    corpus_version: Optional[str] = Field(None, description="Corpus snapshot version")
    index_configuration: Dict[str, Any] = Field(default_factory=dict, description="Index config parameters")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Safe client metadata")


class FeedbackRecord(BaseModel):
    """
    Immutable structured feedback record linked to RAG evidence and execution state.
    """
    feedback_id: str = Field(default_factory=lambda: f"fb_{uuid.uuid4().hex[:12]}")
    request_id: str = Field(..., description="Unique request correlation ID")
    tenant_id: str = Field(..., description="Resolved partition tenant")
    principal_id: Optional[str] = Field(None, description="Authenticated principal submitting feedback")
    rating: Optional[int] = Field(None, ge=1, le=5)
    issue_type: Optional[IssueType] = None
    issue_description: Optional[str] = None
    query_sanitized: str = Field(..., description="Privacy-scrubbed user query")
    answer_snippet: str = Field(..., description="Bounded snippet of generated answer")
    pipeline_version: str = Field(default="v1")
    model_version: str = Field(default="gemini-2.5")
    prompt_version: str = Field(default="Phase10ZeroHallucinationPrompt_v2")
    corpus_version: str = Field(default="initial")
    index_configuration: Dict[str, Any] = Field(default_factory=dict)
    quality_state: str = Field(default="passed", description="Quality gate state: passed, failed, unavailable")
    retrieved_evidence_ids: List[str] = Field(default_factory=list)
    citation_doc_ids: List[str] = Field(default_factory=list)
    stage_latencies: Dict[str, float] = Field(default_factory=dict)
    is_refusal: bool = False
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    expires_at: str = Field(
        default_factory=lambda: (datetime.now(timezone.utc) + timedelta(days=90)).isoformat(),
        description="Retention expiry timestamp (default 90 days)",
    )
    is_deleted: bool = False
    privacy_sanitized: bool = True


# -----------------------------------------------------------------------------
# HUMAN REVIEW WORKFLOW CONTRACTS
# -----------------------------------------------------------------------------

class ReviewSubmissionRequest(BaseModel):
    """Reviewer submission for triaging or updating a feedback case."""
    status: ReviewStatus
    severity: ReviewSeverity = ReviewSeverity.MEDIUM
    expected_answer_notes: Optional[str] = None
    expected_doc_ids: List[str] = Field(default_factory=list)
    expected_chunk_ids: List[str] = Field(default_factory=list)
    expected_evidence: List[Dict[str, Any]] = Field(default_factory=list)
    forbidden_doc_ids: List[str] = Field(default_factory=list)
    expected_refusal: bool = False
    target_query_category: str = "direct_lookup"
    review_notes: Optional[str] = None


class ReviewRecord(BaseModel):
    """
    Human review record managing the triage and evaluation case lifecycle.
    Keeps raw feedback immutable while tracking reviewer decisions.
    """
    review_id: str = Field(default_factory=lambda: f"rev_{uuid.uuid4().hex[:12]}")
    feedback_id: str = Field(..., description="Reference to immutable FeedbackRecord")
    tenant_id: str = Field(..., description="Tenant partition identifier")
    status: ReviewStatus = Field(default=ReviewStatus.NEW)
    severity: ReviewSeverity = Field(default=ReviewSeverity.MEDIUM)
    reviewer_id: str = Field(..., description="Identifier of the triaging reviewer")
    expected_answer_notes: Optional[str] = None
    expected_doc_ids: List[str] = Field(default_factory=list)
    expected_chunk_ids: List[str] = Field(default_factory=list)
    expected_evidence: List[Dict[str, Any]] = Field(default_factory=list)
    forbidden_doc_ids: List[str] = Field(default_factory=list)
    expected_refusal: bool = False
    target_query_category: str = Field(default="direct_lookup")
    review_notes: Optional[str] = None
    revisions: List[Dict[str, Any]] = Field(default_factory=list, description="Audit log of state changes")
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def transition_to(
        self,
        new_status: ReviewStatus,
        reviewer_id: str,
        note: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> None:
        """
        Executes a validated status transition in the review state machine.
        Raises ValueError if transition is invalid.
        """
        allowed = ALLOWED_REVIEW_TRANSITIONS.get(self.status, set())
        if new_status not in allowed:
            raise ValueError(
                f"Invalid review transition: '{self.status.value}' cannot transition to '{new_status.value}'. "
                f"Allowed target states: {[s.value for s in allowed]}"
            )

        actual_note = notes if notes is not None else note
        # Record revision in audit log
        now_str = datetime.now(timezone.utc).isoformat()
        self.revisions.append({
            "from_status": self.status.value,
            "to_status": new_status.value,
            "reviewer_id": reviewer_id,
            "timestamp": now_str,
            "note": actual_note,
        })
        self.status = new_status
        self.reviewer_id = reviewer_id
        self.updated_at = now_str
        if actual_note:
            self.review_notes = actual_note

    def to_evaluation_case_dict(self, feedback: FeedbackRecord) -> Dict[str, Any]:
        """
        Converts this accepted review and its source feedback into a standard,
        versioned EvaluationCase dict compatible with the evaluation framework.
        """
        case_id = f"CASE_REV_{self.review_id[-8:].upper()}"
        return {
            "case_id": case_id,
            "tenant_id": self.tenant_id,
            "query": feedback.query_sanitized,
            "category": self.target_query_category,
            "expected_doc_ids": self.expected_doc_ids,
            "expected_chunk_ids": self.expected_chunk_ids,
            "expected_evidence": self.expected_evidence,
            "expected_answer_notes": self.expected_answer_notes,
            "expected_refusal": self.expected_refusal,
            "forbidden_doc_ids": self.forbidden_doc_ids,
            "relevance_grades": {doc: 3.0 for doc in self.expected_doc_ids},
            "metadata": {
                "source": "user_feedback_review",
                "feedback_id": feedback.feedback_id,
                "review_id": self.review_id,
                "severity": self.severity.value,
                "issue_type": feedback.issue_type.value if feedback.issue_type else None,
                "corpus_version": feedback.corpus_version,
                "model_version": feedback.model_version,
                "reviewed_at": self.updated_at,
            },
        }

    def to_evaluation_case(self, feedback: FeedbackRecord) -> Any:
        """
        Returns a strongly typed EvaluationCase instance if available, or dict.
        """
        case_dict = self.to_evaluation_case_dict(feedback)
        try:
            from evaluation.schemas import EvaluationCase
            return EvaluationCase(**case_dict)
        except Exception:
            return case_dict
