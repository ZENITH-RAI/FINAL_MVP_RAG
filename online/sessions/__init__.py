"""
Online Multi-Turn Conversation & Session Management Package.
Provides safe, bounded, source-aware session storage and optimistic locking.
"""

from .config import SessionConfig
from .schemas import ChatMessageRecord, SessionData, SessionInfoResponse
from .store import (
    BaseSessionStore,
    BoundedMemorySessionStore,
    ConcurrentSessionConflictError,
    PostgresSessionStore,
    SessionExpiredError,
    SessionNotFoundError,
    SessionOwnershipError,
    get_session_store,
)

__all__ = [
    "SessionConfig",
    "ChatMessageRecord",
    "SessionData",
    "SessionInfoResponse",
    "BaseSessionStore",
    "BoundedMemorySessionStore",
    "PostgresSessionStore",
    "ConcurrentSessionConflictError",
    "SessionNotFoundError",
    "SessionExpiredError",
    "SessionOwnershipError",
    "get_session_store",
]
