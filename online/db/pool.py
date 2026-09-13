"""
High-Performance Asynchronous PostgreSQL Connection Pool with pgvector.

Provides lifecycle-managed, non-blocking connection pooling via asyncpg
for FastAPI online endpoints and Phase 8 Hybrid Retrieval.
"""

import asyncio
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, Optional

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


class AsyncDatabasePool:
    """
    Singleton connection pool manager using asyncpg and pgvector.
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
        self.host = host or os.getenv("POSTGRES_HOST", "localhost")
        self.port = int(port or os.getenv("POSTGRES_PORT", 5432))
        self.user = user or os.getenv("POSTGRES_USER", "postgres")
        self.password = password or os.getenv("POSTGRES_PASSWORD", "zenith123")
        self.database = database or os.getenv("POSTGRES_DB", "Ragstore")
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
    async def acquire(self) -> AsyncGenerator[asyncpg.Connection, None]:
        """Context manager to acquire and return a connection from the pool."""
        pool = await self.get_pool()
        async with pool.acquire() as connection:
            yield connection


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
async def acquire_connection() -> AsyncGenerator[asyncpg.Connection, None]:
    """Convenience context manager to acquire a connection from the pool."""
    async with AsyncDatabasePool.get_instance().acquire() as conn:
        yield conn
