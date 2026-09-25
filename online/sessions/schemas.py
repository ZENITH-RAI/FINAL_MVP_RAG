"""
Strongly typed data contracts for Multi-Turn Sessions and Conversation History.
"""

import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ChatMessageRecord(BaseModel):
    """An individual bounded conversational turn."""
    role: str = Field(..., description="Role of the sender: 'user' or 'assistant'")
    content: str = Field(..., description="Message text")
    turn_index: int = Field(default=0, description="Sequential 0-indexed turn counter")
    timestamp: float = Field(default_factory=time.time, description="Epoch timestamp of message")
    token_count: int = Field(default=0, description="Estimated token count of this message")
    citations: Optional[List[Any]] = Field(
        default=None,
        description="Verified citation provenance (for verification only, not treated as source evidence)"
    )


class SessionData(BaseModel):
    """Complete durable session state with optimistic locking version counter."""
    session_id: str = Field(..., description="Unique server-generated session identifier")
    tenant_id: str = Field(..., description="Tenant identifier to which session is bound")
    principal_id: str = Field(..., description="Authenticated caller principal hash")
    version: int = Field(default=1, description="Optimistic locking version counter")
    corpus_version: str = Field(default="initial", description="Tenant corpus version snapshot")
    is_stale: bool = Field(default=False, description="True if tenant corpus version changed after session creation")
    messages: List[ChatMessageRecord] = Field(default_factory=list, description="Bounded message history")
    summary: Optional[str] = Field(default=None, description="Bounded summary of older pruned turns")
    turn_count: int = Field(default=0, description="Total turns processed in this session")
    total_tokens: int = Field(default=0, description="Sum of estimated tokens in current messages")
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    expires_at: float = Field(default_factory=time.time)

    def is_expired(self, current_time: Optional[float] = None) -> bool:
        now = current_time if current_time is not None else time.time()
        return now >= self.expires_at


class SessionInfoResponse(BaseModel):
    """Safe session metadata for administrative or client telemetry inspection."""
    session_id: str
    tenant_id: str
    version: int
    corpus_version: str
    turn_count: int
    total_tokens: int
    is_stale: bool
    created_at: float
    updated_at: float
    expires_at: float
    ttl_remaining_s: float


class SessionCreateResponse(BaseModel):
    """Response returned upon explicit session creation."""
    session_id: str
    tenant_id: str
    corpus_version: str
    created_at: float
    expires_at: float
    ttl_seconds: float
