"""
Durable, bounded session storage abstraction for multi-worker production RAG.

Backends:
- PostgresSessionStore: Production backend utilizing PostgreSQL with row-level optimistic locking.
- BoundedMemorySessionStore: In-memory development/testing store with strict concurrency bounds and LRU eviction.
"""

from abc import ABC, abstractmethod
import asyncio
from collections import OrderedDict
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import psycopg2
from psycopg2.extras import RealDictCursor

from .config import SessionConfig
from .schemas import ChatMessageRecord, SessionData

logger = logging.getLogger("online.sessions.store")


# -----------------------------------------------------------------------------
# EXCEPTIONS
# -----------------------------------------------------------------------------
class SessionError(Exception):
    """Base exception for conversation session errors."""
    pass


class SessionNotFoundError(SessionError):
    """Raised when a requested session_id does not exist."""
    pass


class SessionExpiredError(SessionError):
    """Raised when a session's TTL has expired."""
    pass


class SessionOwnershipError(SessionError):
    """Raised when caller tenant_id or principal_id does not match session owner."""
    pass


class ConcurrentSessionConflictError(SessionError):
    """Raised when an optimistic lock conflict occurs during concurrent updates."""
    pass


# -----------------------------------------------------------------------------
# HELPER: BOUNDING & SUMMARIZATION
# -----------------------------------------------------------------------------
def estimate_token_count(text: str) -> int:
    """Estimates tokens conservatively (approx 1.3 tokens per whitespace-separated word)."""
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.3))


def prune_and_bound_history(
    messages: List[ChatMessageRecord],
    max_turns: int,
    max_tokens: int,
    existing_summary: Optional[str] = None,
) -> Tuple[List[ChatMessageRecord], int, Optional[str]]:
    """
    Enforces turn and token bounds on message history.
    If turns exceed bounds, older user queries are compressed into a non-factual
    constraint summary, and older assistant responses are truncated without fabricating facts.
    """
    if not messages:
        return [], 0, existing_summary

    pruned = list(messages)
    summary_parts: List[str] = [existing_summary] if existing_summary else []

    # 1. Enforce max turns (each user + assistant pair = 2 messages)
    max_msg_count = max(2, max_turns * 2)
    while len(pruned) > max_msg_count:
        dropped = pruned.pop(0)
        if dropped.role == "user" and len(summary_parts) < 3:
            # Preserve user constraint topic only; never treat assistant output as facts
            clean_q = dropped.content[:120].replace("\n", " ").strip()
            summary_parts.append(f"User inquired: '{clean_q}'")

    # 2. Enforce max token budget
    total_tokens = sum(m.token_count for m in pruned)
    while total_tokens > max_tokens and len(pruned) > 2:
        dropped = pruned.pop(0)
        total_tokens -= dropped.token_count
        if dropped.role == "user" and len(summary_parts) < 3:
            clean_q = dropped.content[:120].replace("\n", " ").strip()
            summary_parts.append(f"User inquired: '{clean_q}'")

    new_summary = " | ".join(summary_parts) if summary_parts else None
    return pruned, total_tokens, new_summary


# -----------------------------------------------------------------------------
# ABSTRACT SESSION STORE
# -----------------------------------------------------------------------------
class BaseSessionStore(ABC):
    """Abstract interface for multi-worker conversation session storage."""

    @abstractmethod
    def get_session(
        self, session_id: str, tenant_id: str, principal_id: str
    ) -> Optional[SessionData]:
        """Fetches and validates session ownership and expiration."""
        pass

    @abstractmethod
    def create_session(
        self,
        tenant_id: str,
        principal_id: str,
        corpus_version: str = "initial",
        ttl_seconds: Optional[float] = None,
    ) -> SessionData:
        """Creates a new bounded session bound to tenant and authenticated principal."""
        pass

    @abstractmethod
    def append_turn(
        self,
        session_id: str,
        tenant_id: str,
        principal_id: str,
        expected_version: int,
        user_query: str,
        assistant_answer: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        current_corpus_version: Optional[str] = None,
    ) -> SessionData:
        """
        Appends user query and assistant answer under optimistic concurrency control.
        Raises ConcurrentSessionConflictError on version mismatch.
        """
        pass

    @abstractmethod
    def delete_session(
        self, session_id: str, tenant_id: str, principal_id: str
    ) -> bool:
        """Explicitly deletes a session verifying ownership."""
        pass

    @abstractmethod
    def purge_expired(self) -> int:
        """Removes expired sessions across all tenants."""
        pass


# -----------------------------------------------------------------------------
# IN-MEMORY BOUNDED SESSION STORE (FOR DEVELOPMENT & TESTS)
# -----------------------------------------------------------------------------
class BoundedMemorySessionStore(BaseSessionStore):
    """
    Thread-safe in-memory session store enforcing strict bounds,
    per-tenant limits, TTL expiration, and optimistic concurrency versioning.
    """

    def __init__(self, config: Optional[SessionConfig] = None) -> None:
        self.config = config or SessionConfig.from_env()
        self._sessions: OrderedDict[str, SessionData] = OrderedDict()
        self._tenant_counts: Dict[str, int] = {}
        self._lock = threading.Lock()

    def _generate_id(self) -> str:
        return f"sess_{int(time.time() * 1000)}_{os.urandom(8).hex()}"

    def get_session(
        self, session_id: str, tenant_id: str, principal_id: str
    ) -> Optional[SessionData]:
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return None

            if session.is_expired():
                # Clean up expired session
                del self._sessions[session_id]
                self._tenant_counts[session.tenant_id] = max(
                    0, self._tenant_counts.get(session.tenant_id, 1) - 1
                )
                raise SessionExpiredError(f"Session '{session_id}' has expired.")

            # Validate strict tenant and principal ownership
            if session.tenant_id != tenant_id or session.principal_id != principal_id:
                raise SessionOwnershipError(
                    f"Session '{session_id}' belongs to tenant '{session.tenant_id}' / principal '{session.principal_id}', not '{tenant_id}' / '{principal_id}'."
                )

            # Move to end for LRU tracking
            self._sessions.move_to_end(session_id)
            return session.model_copy(deep=True)

    def create_session(
        self,
        tenant_id: str,
        principal_id: str,
        corpus_version: str = "initial",
        ttl_seconds: Optional[float] = None,
    ) -> SessionData:
        with self._lock:
            now = time.time()
            ttl = ttl_seconds or self.config.default_ttl_seconds

            # Enforce capacity limits via LRU eviction if full
            while len(self._sessions) >= self.config.max_global_sessions:
                old_id, old_sess = self._sessions.popitem(last=False)
                self._tenant_counts[old_sess.tenant_id] = max(
                    0, self._tenant_counts.get(old_sess.tenant_id, 1) - 1
                )

            # Check tenant session quota
            t_count = self._tenant_counts.get(tenant_id, 0)
            if t_count >= self.config.max_sessions_per_tenant:
                # Evict oldest session of this tenant
                for s_id, s_data in list(self._sessions.items()):
                    if s_data.tenant_id == tenant_id:
                        del self._sessions[s_id]
                        self._tenant_counts[tenant_id] -= 1
                        break

            new_id = self._generate_id()
            session = SessionData(
                session_id=new_id,
                tenant_id=tenant_id,
                principal_id=principal_id,
                version=1,
                corpus_version=corpus_version,
                is_stale=False,
                messages=[],
                summary=None,
                turn_count=0,
                total_tokens=0,
                created_at=now,
                updated_at=now,
                expires_at=now + ttl,
            )

            self._sessions[new_id] = session
            self._tenant_counts[tenant_id] = self._tenant_counts.get(tenant_id, 0) + 1
            return session.model_copy(deep=True)

    def append_turn(
        self,
        session_id: str,
        tenant_id: str,
        principal_id: str,
        expected_version: int,
        user_query: str,
        assistant_answer: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        current_corpus_version: Optional[str] = None,
    ) -> SessionData:
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                raise SessionNotFoundError(f"Session '{session_id}' not found.")

            if session.is_expired():
                del self._sessions[session_id]
                self._tenant_counts[session.tenant_id] = max(
                    0, self._tenant_counts.get(session.tenant_id, 1) - 1
                )
                raise SessionExpiredError(f"Session '{session_id}' has expired.")

            if session.tenant_id != tenant_id or session.principal_id != principal_id:
                raise SessionOwnershipError(
                    f"Session ownership mismatch for session '{session_id}'."
                )

            # Optimistic Locking Check
            if session.version != expected_version:
                raise ConcurrentSessionConflictError(
                    f"Concurrent modification detected on session '{session_id}'. "
                    f"Expected version {expected_version}, found version {session.version}."
                )

            now = time.time()
            u_tok = estimate_token_count(user_query)
            a_tok = estimate_token_count(assistant_answer)

            # Check if corpus version changed
            is_stale = session.is_stale
            active_corpus_ver = session.corpus_version
            if current_corpus_version and current_corpus_version != session.corpus_version:
                is_stale = True
                active_corpus_ver = current_corpus_version
                # Invalidate/prune old assistant turns so superseded facts do not bias rewriting
                pruned_msgs = [m for m in session.messages if m.role == "user"]
                session.messages = pruned_msgs

            turn_idx = session.turn_count
            user_msg = ChatMessageRecord(
                role="user",
                content=user_query,
                turn_index=turn_idx,
                timestamp=now,
                token_count=u_tok,
                citations=None,
            )
            asst_msg = ChatMessageRecord(
                role="assistant",
                content=assistant_answer,
                turn_index=turn_idx,
                timestamp=now + 0.001,
                token_count=a_tok,
                citations=citations,
            )

            current_msgs = list(session.messages) + [user_msg, asst_msg]
            bounded_msgs, tot_tokens, summary = prune_and_bound_history(
                messages=current_msgs,
                max_turns=self.config.max_turns,
                max_tokens=self.config.max_stored_tokens,
                existing_summary=session.summary,
            )

            # Update session state atomically
            session.version += 1
            session.messages = bounded_msgs
            session.total_tokens = tot_tokens
            session.summary = summary
            session.turn_count += 1
            session.corpus_version = active_corpus_ver
            session.is_stale = is_stale
            session.updated_at = now
            session.expires_at = now + self.config.default_ttl_seconds

            self._sessions.move_to_end(session_id)
            return session.model_copy(deep=True)

    def delete_session(
        self, session_id: str, tenant_id: str, principal_id: str
    ) -> bool:
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False

            if session.tenant_id != tenant_id or session.principal_id != principal_id:
                raise SessionOwnershipError(
                    f"Session ownership mismatch for delete on session '{session_id}'."
                )

            del self._sessions[session_id]
            self._tenant_counts[tenant_id] = max(
                0, self._tenant_counts.get(tenant_id, 1) - 1
            )
            return True

    def purge_expired(self) -> int:
        with self._lock:
            now = time.time()
            expired_ids = [s_id for s_id, s in self._sessions.items() if s.is_expired(now)]
            for s_id in expired_ids:
                s = self._sessions.pop(s_id)
                self._tenant_counts[s.tenant_id] = max(
                    0, self._tenant_counts.get(s.tenant_id, 1) - 1
                )
            return len(expired_ids)


# -----------------------------------------------------------------------------
# POSTGRESQL DURABLE SESSION STORE (PRODUCTION BACKEND)
# -----------------------------------------------------------------------------
class PostgresSessionStore(BaseSessionStore):
    """
    Production-grade durable PostgreSQL session store using optimistic locking
    via version compare-and-swap on `rag_conversation_sessions`.
    """

    def __init__(self, config: Optional[SessionConfig] = None) -> None:
        self.config = config or SessionConfig.from_env()
        self._init_db()

    def _get_connection(self, tenant_id: Optional[str] = None, is_platform_admin: bool = False):
        conn = psycopg2.connect(
            host=self.config.db_host,
            port=self.config.db_port,
            user=self.config.db_user,
            password=self.config.db_password,
            dbname=self.config.db_name,
        )
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT set_config('app.current_tenant', %s, false), "
                    "set_config('app.is_platform_admin', %s, false), "
                    "set_config('app.is_admin', %s, false);",
                    (
                        str(tenant_id).strip() if tenant_id else "",
                        "true" if is_platform_admin else "false",
                        "true" if is_platform_admin else "false",
                    ),
                )
        except Exception as e:
            logger.warning(f"[SESSION_STORE] Failed to set tenant RLS context on connection: {e}")
        return conn

    def _init_db(self) -> None:
        """Executes table and index DDL on startup if not present."""
        try:
            with self._get_connection() as conn:
                try:
                    from migrations.runner import apply_migrations
                    applied = apply_migrations(conn)
                    if applied:
                        logger.info(f"SessionStore applied migrations: {applied}")
                except Exception as mig_err:
                    schema_file = Path(__file__).resolve().parent / "session_schema.sql"
                    if schema_file.exists():
                        with conn.cursor() as cur:
                            cur.execute(schema_file.read_text(encoding="utf-8"))
                        conn.commit()
            logger.info("rag_conversation_sessions table schema verified.")
        except Exception as e:
            logger.warning(f"Failed to auto-initialize rag_conversation_sessions: {e}")

    def _generate_id(self) -> str:
        return f"sess_{int(time.time() * 1000)}_{os.urandom(8).hex()}"

    def get_session(
        self, session_id: str, tenant_id: str, principal_id: str
    ) -> Optional[SessionData]:
        try:
            with self._get_connection(tenant_id=tenant_id) as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(
                        """
                        SELECT session_id, tenant_id, principal_id, version, corpus_version,
                               is_stale, messages, summary, turn_count, total_tokens,
                               EXTRACT(EPOCH FROM created_at) as created_at,
                               EXTRACT(EPOCH FROM updated_at) as updated_at,
                               EXTRACT(EPOCH FROM expires_at) as expires_at
                        FROM rag_conversation_sessions
                        WHERE session_id = %s;
                        """,
                        (session_id,),
                    )
                    row = cur.fetchone()
                    if not row:
                        return None

                    now = time.time()
                    if now >= row["expires_at"]:
                        cur.execute("DELETE FROM rag_conversation_sessions WHERE session_id = %s;", (session_id,))
                        conn.commit()
                        raise SessionExpiredError(f"Session '{session_id}' has expired.")

                    if row["tenant_id"] != tenant_id or row["principal_id"] != principal_id:
                        raise SessionOwnershipError(
                            f"Session ownership mismatch for session '{session_id}'."
                        )

                    raw_msgs = row["messages"]
                    if isinstance(raw_msgs, str):
                        raw_msgs = json.loads(raw_msgs)
                    parsed_msgs = [ChatMessageRecord(**m) for m in raw_msgs]

                    return SessionData(
                        session_id=row["session_id"],
                        tenant_id=row["tenant_id"],
                        principal_id=row["principal_id"],
                        version=row["version"],
                        corpus_version=row["corpus_version"],
                        is_stale=row["is_stale"],
                        messages=parsed_msgs,
                        summary=row["summary"],
                        turn_count=row["turn_count"],
                        total_tokens=row["total_tokens"],
                        created_at=row["created_at"],
                        updated_at=row["updated_at"],
                        expires_at=row["expires_at"],
                    )
        except (SessionExpiredError, SessionOwnershipError):
            raise
        except Exception as e:
            logger.error(f"Postgres get_session failed: {e}")
            raise SessionError(str(e))

    def create_session(
        self,
        tenant_id: str,
        principal_id: str,
        corpus_version: str = "initial",
        ttl_seconds: Optional[float] = None,
    ) -> SessionData:
        new_id = self._generate_id()
        ttl = ttl_seconds or self.config.default_ttl_seconds
        now = time.time()
        try:
            with self._get_connection(tenant_id=tenant_id) as conn:
                with conn.cursor() as cur:
                    # Enforce tenant session count quota
                    cur.execute(
                        "SELECT COUNT(*) FROM rag_conversation_sessions WHERE tenant_id = %s;",
                        (tenant_id,),
                    )
                    t_count = cur.fetchone()[0]
                    if t_count >= self.config.max_sessions_per_tenant:
                        cur.execute(
                            """
                            DELETE FROM rag_conversation_sessions
                            WHERE session_id = (
                                SELECT session_id FROM rag_conversation_sessions
                                WHERE tenant_id = %s ORDER BY updated_at ASC LIMIT 1
                            );
                            """,
                            (tenant_id,),
                        )

                    cur.execute(
                        """
                        INSERT INTO rag_conversation_sessions
                        (session_id, tenant_id, principal_id, version, corpus_version,
                         is_stale, messages, summary, turn_count, total_tokens,
                         created_at, updated_at, expires_at)
                        VALUES (%s, %s, %s, 1, %s, FALSE, '[]'::jsonb, NULL, 0, 0,
                                to_timestamp(%s), to_timestamp(%s), to_timestamp(%s))
                        RETURNING version;
                        """,
                        (new_id, tenant_id, principal_id, corpus_version, now, now, now + ttl),
                    )
                conn.commit()

            return SessionData(
                session_id=new_id,
                tenant_id=tenant_id,
                principal_id=principal_id,
                version=1,
                corpus_version=corpus_version,
                is_stale=False,
                messages=[],
                summary=None,
                turn_count=0,
                total_tokens=0,
                created_at=now,
                updated_at=now,
                expires_at=now + ttl,
            )
        except Exception as e:
            logger.error(f"Postgres create_session failed: {e}")
            raise SessionError(str(e))

    def append_turn(
        self,
        session_id: str,
        tenant_id: str,
        principal_id: str,
        expected_version: int,
        user_query: str,
        assistant_answer: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        current_corpus_version: Optional[str] = None,
    ) -> SessionData:
        # 1. Fetch current session to calculate bounded state
        session = self.get_session(session_id, tenant_id, principal_id)
        if not session:
            raise SessionNotFoundError(f"Session '{session_id}' not found.")

        if session.version != expected_version:
            raise ConcurrentSessionConflictError(
                f"Concurrent modification detected on session '{session_id}'. "
                f"Expected version {expected_version}, found {session.version}."
            )

        now = time.time()
        u_tok = estimate_token_count(user_query)
        a_tok = estimate_token_count(assistant_answer)

        is_stale = session.is_stale
        active_corpus_ver = session.corpus_version
        if current_corpus_version and current_corpus_version != session.corpus_version:
            is_stale = True
            active_corpus_ver = current_corpus_version
            pruned_msgs = [m for m in session.messages if m.role == "user"]
            session.messages = pruned_msgs

        turn_idx = session.turn_count
        user_msg = ChatMessageRecord(
            role="user",
            content=user_query,
            turn_index=turn_idx,
            timestamp=now,
            token_count=u_tok,
            citations=None,
        )
        asst_msg = ChatMessageRecord(
            role="assistant",
            content=assistant_answer,
            turn_index=turn_idx,
            timestamp=now + 0.001,
            token_count=a_tok,
            citations=citations,
        )

        current_msgs = list(session.messages) + [user_msg, asst_msg]
        bounded_msgs, tot_tokens, summary = prune_and_bound_history(
            messages=current_msgs,
            max_turns=self.config.max_turns,
            max_tokens=self.config.max_stored_tokens,
            existing_summary=session.summary,
        )

        msgs_json = json.dumps([m.model_dump() for m in bounded_msgs])
        ttl = self.config.default_ttl_seconds

        # 2. Optimistic CAS update
        try:
            with self._get_connection(tenant_id=tenant_id) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE rag_conversation_sessions
                        SET messages = %s::jsonb,
                            version = version + 1,
                            turn_count = %s,
                            total_tokens = %s,
                            summary = %s,
                            is_stale = %s,
                            corpus_version = %s,
                            updated_at = to_timestamp(%s),
                            expires_at = to_timestamp(%s)
                        WHERE session_id = %s
                          AND tenant_id = %s
                          AND principal_id = %s
                          AND version = %s
                        RETURNING version;
                        """,
                        (
                            msgs_json,
                            session.turn_count + 1,
                            tot_tokens,
                            summary,
                            is_stale,
                            active_corpus_ver,
                            now,
                            now + ttl,
                            session_id,
                            tenant_id,
                            principal_id,
                            expected_version,
                        ),
                    )
                    row = cur.fetchone()
                    if not row:
                        # Rowcount 0 indicates concurrent modification or deletion
                        conn.rollback()
                        raise ConcurrentSessionConflictError(
                            f"Concurrent modification on session '{session_id}'."
                        )
                    new_version = row[0]
                conn.commit()

            session.version = new_version
            session.messages = bounded_msgs
            session.total_tokens = tot_tokens
            session.summary = summary
            session.turn_count += 1
            session.corpus_version = active_corpus_ver
            session.is_stale = is_stale
            session.updated_at = now
            session.expires_at = now + ttl
            return session
        except (ConcurrentSessionConflictError, SessionNotFoundError, SessionOwnershipError):
            raise
        except Exception as e:
            logger.error(f"Postgres append_turn failed: {e}")
            raise SessionError(str(e))

    def delete_session(
        self, session_id: str, tenant_id: str, principal_id: str
    ) -> bool:
        try:
            with self._get_connection(tenant_id=tenant_id) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        DELETE FROM rag_conversation_sessions
                        WHERE session_id = %s AND tenant_id = %s AND principal_id = %s;
                        """,
                        (session_id, tenant_id, principal_id),
                    )
                    deleted = cur.rowcount > 0
                conn.commit()
            return deleted
        except Exception as e:
            logger.error(f"Postgres delete_session failed: {e}")
            return False

    def purge_expired(self) -> int:
        try:
            with self._get_connection(is_platform_admin=True) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM rag_conversation_sessions WHERE expires_at <= CURRENT_TIMESTAMP;"
                    )
                    purged = cur.rowcount
                conn.commit()
            return purged
        except Exception as e:
            logger.error(f"Postgres purge_expired failed: {e}")
            return 0


# -----------------------------------------------------------------------------
# FACTORY & GLOBAL SINGLETON
# -----------------------------------------------------------------------------
_STORE_INSTANCE: Optional[BaseSessionStore] = None
_STORE_LOCK = threading.Lock()


def get_session_store(config: Optional[SessionConfig] = None) -> BaseSessionStore:
    """
    Returns configured session store instance.
    Falls back to BoundedMemorySessionStore if PostgreSQL is not reachable or requested.
    """
    global _STORE_INSTANCE
    with _STORE_LOCK:
        if _STORE_INSTANCE is not None:
            return _STORE_INSTANCE

        active_cfg = config or SessionConfig.from_env()
        if active_cfg.storage_backend == "postgres":
            try:
                store = PostgresSessionStore(config=active_cfg)
                # Test connectivity
                with store._get_connection() as conn:
                    with conn.cursor() as cur:
                        cur.execute("SELECT 1;")
                _STORE_INSTANCE = store
                logger.info("Using PostgresSessionStore for multi-turn conversation storage.")
                return _STORE_INSTANCE
            except Exception as e:
                logger.warning(
                    f"Failed to connect to PostgreSQL for session store ({e}). Falling back to BoundedMemorySessionStore."
                )

        _STORE_INSTANCE = BoundedMemorySessionStore(config=active_cfg)
        logger.info("Using BoundedMemorySessionStore for multi-turn conversation storage.")
        return _STORE_INSTANCE


def reset_session_store_for_tests(store: Optional[BaseSessionStore] = None) -> None:
    """Helper to reset global session store in tests."""
    global _STORE_INSTANCE
    with _STORE_LOCK:
        _STORE_INSTANCE = store
