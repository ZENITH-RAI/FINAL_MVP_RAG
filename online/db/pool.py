"""
High-Performance Asynchronous PostgreSQL Connection Pool with pgvector.

Provides lifecycle-managed, non-blocking connection pooling via asyncpg
for FastAPI online endpoints and Phase 8 Hybrid Retrieval.
"""

import asyncio
from contextlib import asynccontextmanager
import contextvars
import logging
import os
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, Optional, Tuple

import asyncpg
import dotenv
import pgvector.asyncpg

logger = logging.getLogger("online.db.pool")

# Ensure environment variables are loaded
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if (_PROJECT_ROOT / "offline" / ".env").exists():
    dotenv.load_dotenv(_PROJECT_ROOT / "offline" / ".env")
if (_PROJECT_ROOT / ".env").exists():
    dotenv.load_dotenv(_PROJECT_ROOT / ".env")


try:
    from core.config import get_config
    _db_defaults = get_config().db
except Exception:
    _db_defaults = None


# -----------------------------------------------------------------------------
# ASYNC EXECUTION CONTEXT VARIABLES (COROUTINE-LOCAL TENANT PROPAGATION)
# -----------------------------------------------------------------------------
current_tenant_context: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "current_tenant_context", default=None
)
current_is_admin_context: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "current_is_admin_context", default=False
)


def set_current_tenant_context(tenant_id: Optional[str], is_platform_admin: bool = False) -> Tuple[Any, Any]:
    """Binds authenticated tenant and admin identity to the current async context."""
    t_token = current_tenant_context.set(str(tenant_id).strip() if tenant_id else None)
    a_token = current_is_admin_context.set(bool(is_platform_admin))
    return t_token, a_token


def reset_current_tenant_context(tokens: Tuple[Any, Any]) -> None:
    """Restores prior context tokens."""
    current_tenant_context.reset(tokens[0])
    current_is_admin_context.reset(tokens[1])


class AsyncDatabasePool:
    """
    Singleton connection pool manager using asyncpg and pgvector.
    Guarantees strict Row-Level Security (RLS) tenant isolation on every checkout.
    """

    _instance: Optional["AsyncDatabasePool"] = None
    _pool: Optional[asyncpg.Pool] = None
    _lock: asyncio.Lock = asyncio.Lock()

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        database: Optional[str] = None,
        min_size: int = 2,
        max_size: int = 20,
        command_timeout: float = 15.0,
    ) -> None:
        cfg = _db_defaults or (get_config().db if "get_config" in globals() else None)
        self.host = host or (cfg.host if cfg else os.getenv("POSTGRES_HOST", "localhost"))
        self.port = int(port or (cfg.port if cfg else int(os.getenv("POSTGRES_PORT", 5432))))
        self.user = user or (cfg.user if cfg else os.getenv("POSTGRES_USER", "postgres"))
        self.password = password or (cfg.password if cfg else os.getenv("POSTGRES_PASSWORD", ""))
        self.database = database or (cfg.database if cfg else os.getenv("POSTGRES_DB", "Ragstore"))
        self.min_size = min_size
        self.max_size = max_size
        self.command_timeout = command_timeout

    @classmethod
    def get_instance(cls) -> "AsyncDatabasePool":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @staticmethod
    async def _init_connection(conn: asyncpg.Connection) -> None:
        """Callback to register pgvector types on newly spawned pool connections."""
        await pgvector.asyncpg.register_vector(conn)

    async def initialize(self) -> asyncpg.Pool:
        """Initializes and opens the asyncpg connection pool if not already active."""
        async with self._lock:
            if self._pool is None or self._pool._closed:
                logger.info(
                    f"[ASYNC_DB] Opening asyncpg pool ({self.database} @ {self.host}:{self.port}, "
                    f"min={self.min_size}, max={self.max_size})..."
                )
                self._pool = await asyncpg.create_pool(
                    host=self.host,
                    port=self.port,
                    user=self.user,
                    password=self.password,
                    database=self.database,
                    min_size=self.min_size,
                    max_size=self.max_size,
                    command_timeout=self.command_timeout,
                    init=self._init_connection,
                )
                logger.info("[ASYNC_DB] asyncpg connection pool successfully established with pgvector.")
            return self._pool

    async def get_pool(self) -> asyncpg.Pool:
        """Returns the active pool, initializing if necessary."""
        if self._pool is None or self._pool._closed:
            return await self.initialize()
        return self._pool

    async def close(self) -> None:
        """Gracefully closes all connections in the pool."""
        async with self._lock:
            if self._pool is not None and not self._pool._closed:
                logger.info("[ASYNC_DB] Closing asyncpg connection pool...")
                await self._pool.close()
                self._pool = None
                logger.info("[ASYNC_DB] asyncpg connection pool closed.")

    @asynccontextmanager
    async def acquire(
        self,
        tenant_id: Optional[str] = None,
        is_platform_admin: Optional[bool] = None,
    ) -> AsyncGenerator[asyncpg.Connection, None]:
        """
        Context manager to acquire and return a connection from the pool.
        Strictly sets PostgreSQL Row-Level Security (RLS) session parameters:
          - app.current_tenant
          - app.is_platform_admin
          - app.is_admin
        and resets them before releasing the connection back to the pool.
        """
        pool = await self.get_pool()
        resolved_tenant = tenant_id if tenant_id is not None else current_tenant_context.get()
        resolved_admin = is_platform_admin if is_platform_admin is not None else current_is_admin_context.get()

        async with pool.acquire() as connection:
            try:
                await connection.execute(
                    "SELECT set_config('app.current_tenant', $1, false), "
                    "set_config('app.is_platform_admin', $2, false), "
                    "set_config('app.is_admin', $2, false);",
                    str(resolved_tenant or ""),
                    "true" if resolved_admin else "false",
                )
                yield connection
            finally:
                # Reset RLS context parameters before returning connection to the pool
                try:
                    await connection.execute(
                        "SELECT set_config('app.current_tenant', '', false), "
                        "set_config('app.is_platform_admin', 'false', false), "
                        "set_config('app.is_admin', 'false', false);"
                    )
                except Exception:
                    pass


# Convenience functional interface
async def init_db_pool(**kwargs) -> asyncpg.Pool:
    """Initializes the global asyncpg connection pool."""
    pool_mgr = AsyncDatabasePool.get_instance()
    if kwargs:
        for k, v in kwargs.items():
            if hasattr(pool_mgr, k):
                setattr(pool_mgr, k, v)
    return await pool_mgr.initialize()


async def get_db_pool() -> asyncpg.Pool:
    """Returns the initialized global asyncpg pool."""
    return await AsyncDatabasePool.get_instance().get_pool()


async def close_db_pool() -> None:
    """Closes the global asyncpg pool."""
    await AsyncDatabasePool.get_instance().close()


@asynccontextmanager
async def acquire_connection(
    tenant_id: Optional[str] = None,
    is_platform_admin: Optional[bool] = None,
) -> AsyncGenerator[asyncpg.Connection, None]:
    """
    Convenience context manager to acquire a connection from the pool.
    Automatically scopes session to tenant_id (or current contextvar) and resets on return.
    """
    async with AsyncDatabasePool.get_instance().acquire(
        tenant_id=tenant_id,
        is_platform_admin=is_platform_admin,
    ) as conn:
        yield conn


@asynccontextmanager
async def scoped_tenant_connection(
    conn: asyncpg.Connection,
    tenant_id: Optional[str] = None,
    is_platform_admin: bool = False,
) -> AsyncGenerator[asyncpg.Connection, None]:
    """Context manager to scope an already-acquired connection to a specific tenant."""
    resolved_tenant = tenant_id if tenant_id is not None else current_tenant_context.get()
    resolved_admin = is_platform_admin or current_is_admin_context.get()
    try:
        if resolved_tenant:
            await conn.execute("SELECT set_config('app.current_tenant', $1, false);", str(resolved_tenant))
        if resolved_admin:
            await conn.execute("SELECT set_config('app.is_platform_admin', 'true', false);")
            await conn.execute("SELECT set_config('app.is_admin', 'true', false);")
        yield conn
    finally:
        try:
            await conn.execute(
                "SELECT set_config('app.current_tenant', '', false), "
                "set_config('app.is_platform_admin', 'false', false), "
                "set_config('app.is_admin', 'false', false);"
            )
        except Exception:
            pass
