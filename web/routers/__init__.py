"""
FastAPI APIRouters for Enterprise Multi-Tenant RAG Platform.
Provides modular endpoints for:
- Authentication & JWT session management (auth)
- Tenant lifecycle & rate limit configuration (tenants)
- Real-time SSE document ingestion & background jobs (ingest)
- Interactive RAG query execution & Phase 10 SSE streaming (query)
- Document lifecycle & storage management (documents)
"""

from .auth import router as auth_router
from .tenants import router as tenants_router
from .ingest import router as ingest_router
from .query import router as query_router
from .documents import router as documents_router

__all__ = [
    "auth_router",
    "tenants_router",
    "ingest_router",
    "query_router",
    "documents_router",
]
