import os
import sys
from pathlib import Path

# Add project root to sys.path
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

# Set environment
os.environ["ENVIRONMENT"] = "development"
os.environ["RAG_AUTH_DEV_BYPASS"] = "false"
os.environ["RAG_TENANT_API_KEYS"] = '{"nepal-key-12345": {"tenant_id": "nepal_ai_corp", "role": "reader"}, "nepal-admin-12345": {"tenant_id": "nepal_ai_corp", "role": "tenant_admin"}, "tenant2-key-67890": {"tenant_id": "tenant_other", "role": "reader"}}'
os.environ["RAG_ADMIN_API_KEY"] = "admin-super-key-99999"
os.environ["RAG_JWT_SECRET"] = "super-secret-jwt-signing-key-32-chars-minimum"
os.environ["POSTGRES_HOST"] = "localhost"
os.environ["POSTGRES_PORT"] = "5432"
os.environ["POSTGRES_USER"] = "postgres"
os.environ["POSTGRES_PASSWORD"] = "zenith123"
os.environ["POSTGRES_DB"] = "Ragstore"
os.environ["RAG_PER_TENANT_MAX_CONCURRENT"] = "15"
os.environ["RAG_PER_TENANT_RATE_LIMIT_RPS"] = "20.0"
os.environ["RAG_PER_TENANT_BURST_CAPACITY"] = "25"
os.environ["RAG_TOTAL_REQUEST_TIMEOUT_S"] = "30.0"
os.environ["RAG_OPTIMIZER_TIMEOUT_S"] = "5.0"
os.environ["RAG_RETRIEVAL_TIMEOUT_S"] = "8.0"
os.environ["RAG_RERANK_TIMEOUT_S"] = "3.5"
os.environ["RAG_GENERATION_TIMEOUT_S"] = "12.0"
os.environ["RAG_EVAL_TIMEOUT_S"] = "3.0"
os.environ["GEMINI_GENERATION_MODEL"] = "gemini-3.1-flash-lite"
os.environ["GEMINI_EVAL_MODEL"] = "gemini-3.1-flash-lite"
os.environ["RAG_EVAL_MODE"] = "deterministic"

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "online.phase10.api:app",
        host="127.0.0.1",
        port=8001,
        log_level="info",
        access_log=True,
    )
