# Enterprise Multi-Tenant RAG Platform (ZenithRAI)

A production-grade, multi-tenant Retrieval-Augmented Generation (RAG) platform featuring end-to-end PDF ingestion, semantic chunking, dense vector embeddings with PostgreSQL `pgvector`, sparse BM25/FTS search with Reciprocal Rank Fusion (RRF), Cross-Encoder reranking (FlashRank), real-time Server-Sent Events (SSE) streaming, deterministic source citations, Redis-backed rate limiting, and enterprise role-based tenant isolation.

---

## Architecture Overview

```
                      +---------------------------------------+
                      |         Web Browser Portals           |
                      |   /client (Q&A)  |  /admin (Ops)      |
                      +-------------------+-------------------+
                                          |
                                          v
+---------------------------------------------------------------------------------+
|                       FastAPI Unified Web Gateway (Port 8000)                   |
|  - Tenant Scope & Bearer / API-Key Auth (online/auth.py)                        |
|  - Redis Token Bucket Rate Limiting (web/rate_limiter.py)                       |
|  - SSE Upload & Processing Progress Gateway (core/jobs.py)                      |
|  - Document & Lifecycle Guardrails (core/upload_guards.py, core/lifecycle.py)   |
+-----------------------------------------+---------------------------------------+
                    |                                         |
     (Offline Ingestion Pipeline)              (Online Query & Retrieval Pipeline)
                    v                                         v
+---------------------------------------+   +---------------------------------------+
| Offline Pipeline (Phases 1-6)         |   | Online Pipeline (Phases 7-10)         |
| 1. Ingestion: PyMuPDF + pdfplumber    |   | 7. Query Understanding & Expansion    |
| 2. Chunking: Heading-aware & tokens   |   | 8. Hybrid Retrieval (HNSW + FTS RRF)  |
| 3. Metadata: Hierarchy & enrichment   |   | 9. Cross-Encoder Reranking & Budget   |
| 4. Semantic Normalization & cleaning  |   | 10. Grounded Generation & SSE Stream  |
| 5. Embedding: gemini-embedding-001    |   +---------------------------------------+
| 6. Storage: PostgreSQL pgvector (HNSW)|                     |
+---------------------------------------+                     v
                    |                       +---------------------------------------+
                    +---------------------> | PostgreSQL 16+ (pgvector) + Redis     |
                                            +---------------------------------------+
```

---

## Prerequisites

- **Python**: 3.10 or higher
- **PostgreSQL**: 16 or 17 with `pgvector` extension enabled
- **Redis**: 6.0+ (used for tenant-scoped rate limiting and semantic caching)
- **Google Gemini API Key**: for embeddings (`gemini-embedding-001`) and generation (`gemini-3.6-flash` or `gemini-3.1-flash-lite`)

---

## Quick Start (Windows)

The simplest way to start the complete platform is the canonical Windows launcher:

```bat
runner.bat
```

This automated launcher will:
1. Automatically detect or activate your virtual environment (`.venv` or system Python).
2. Validate environment variables from `.env`.
3. Verify that PostgreSQL is running (or start the Windows PostgreSQL service if stopped).
4. Run all database migrations up to the current schema (`python -m migrations.runner apply`).
5. Launch the FastAPI server with hot-reload on `http://127.0.0.1:8000`.
6. Automatically open both the **Chat Client** (`/client`) and **Admin Panel** (`/admin`) in your default web browser.

---

## Manual Installation & Setup

### 1. Clone & Set Up Virtual Environment

```powershell
# Clone the repository and navigate to root
cd C:\path\to\RAG

# Create virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

```powershell
copy .env.example .env
```

Ensure the following primary variables are configured in `.env`:

```env
# Application Environment
ENVIRONMENT=development
LOG_LEVEL=INFO

# Gemini AI Configuration
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_GENERATION_MODEL=gemini-3.6-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001

# PostgreSQL & pgvector (Note: use 127.0.0.1 for local Windows PostgreSQL)
POSTGRES_HOST=127.0.0.1
POSTGRES_PORT=5432
POSTGRES_USER=postgres
POSTGRES_PASSWORD=zenith123
POSTGRES_DB=Ragstore
POSTGRES_SSLMODE=disable

# Redis Configuration (Rate Limiting & Caching)
REDIS_HOST=127.0.0.1
REDIS_PORT=6379
REDIS_DB=0
REDIS_PASSWORD=

# Security & Multi-Tenancy
RAG_AUTH_DEV_BYPASS=false
RAG_ADMIN_API_KEY=admin-super-key-99999
RAG_JWT_SECRET=super-secret-jwt-signing-key-32-chars-minimum
RAG_TENANT_API_KEYS={"nepal-key-12345": {"tenant_id": "nepal_ai_corp", "role": "reader"}, "nepal-admin-12345": {"tenant_id": "nepal_ai_corp", "role": "tenant_admin"}}
```

### 4. Start PostgreSQL and Redis (via Docker Compose optional)

If you do not have local native services installed, start them with Docker Compose:

```powershell
docker-compose up -d postgres redis
```

### 5. Apply Database Migrations

Run the database schema migrations against PostgreSQL:

```powershell
python -m migrations.runner apply
```

### 6. Start the Web Server

```powershell
uvicorn web.app:app --host 127.0.0.1 --port 8000 --reload
```

---

## Application Access & Endpoints

| Portal / Resource | URL | Description |
|---|---|---|
| **Client Portal** | `http://127.0.0.1:8000/client` | Interactive chat interface with real-time SSE streaming, collapsible chunk inspection, and grounded citation pills. |
| **Admin Dashboard** | `http://127.0.0.1:8000/admin` | Document upload, real-time ingestion pipeline SSE visualizer, tenant corpus manager, and rate limit settings. |
| **Liveness Check** | `http://127.0.0.1:8000/health/live` | Health probe reporting process and event loop status. |
| **Readiness Check** | `http://127.0.0.1:8000/health/ready` | Deep probe validating PostgreSQL pool, Redis connection, and storage paths. |
| **OpenAPI Docs** | `http://127.0.0.1:8000/docs` | Swagger UI documentation for all REST and streaming endpoints. |

---

## Core Workflows

### 1. Document Upload & Ingestion
1. Open `http://127.0.0.1:8000/admin`.
2. Select your tenant (e.g., `nepal_ai_corp`).
3. Choose a `.pdf` document and submit.
4. The admin UI listens to Server-Sent Events (`/api/jobs/{job_id}/events`) as the document executes through Phases 1 to 6 in real time:
   - File validation & upload guards (`core/upload_guards.py`)
   - Text & layout extraction (`offline/phase1_ingestion`)
   - Structural chunking (`offline/phase2_chunking`)
   - Metadata extraction & summary (`offline/phase3_metadata`)
   - Semantic normalization (`offline/phase4_normalization`)
   - Dense vector generation (`offline/phase5_embedding`)
   - pgvector HNSW insertion (`offline/phase6_storage`)

### 2. Client Q&A & Streaming Chat
1. Open `http://127.0.0.1:8000/client`.
2. Select tenant `nepal_ai_corp` and set your API key (`nepal-key-12345`).
3. Ask a question (e.g. *"What is the peak request rate handled by the edge tier?"*).
4. The system executes:
   - Query intent parsing & expansion (Phase 7)
   - Hybrid retrieval with pgvector HNSW + FTS GIN and Reciprocal Rank Fusion (Phase 8)
   - Cross-Encoder reranking and token budget assembly (Phase 9)
   - Streamed answer generation with verified citation cards (Phase 10)

---

## Operational Scripts

| Script | Purpose |
|---|---|
| `scripts/start_server.py` | Direct Python launcher for the Phase 10 online API service. |
| `scripts/reindex.py` | Rebuilds or optimizes pgvector HNSW/IVFFlat indexes for a tenant. |
| `scripts/backup.py` | Creates automated backups of the PostgreSQL document database. |
| `scripts/restore.py` | Restores database snapshots safely. |
| `scripts/rollback.py` | 4-tier rollback controller (Application, Database, Corpus, Configuration). |
| `scripts/rotate_secrets.py` | Safely rotates API keys, JWT signing keys, and tenant credentials. |

---

## Project Structure

```
├── core/                       # Shared guardrails, upload validation, jobs, lifecycle
├── docker-compose.yml          # Local container definitions (PostgreSQL + pgvector, Redis)
├── Dockerfile                  # Application container build definition
├── environments/               # Environment configuration profiles
├── evaluation/                 # Quality drift detection, promotion gates, schemas, metrics
├── migrations/                 # PostgreSQL schema migrations (001-008) and runner
├── offline/                    # Ingestion Pipeline (Phases 1-6) and document stores
├── online/                     # Query Pipeline (Phases 7-10), auth, cache, sessions
├── requirements.txt            # Python dependencies
├── requirements.lock           # Pinned dependency lockfile
├── runner.bat                  # Canonical Windows launcher (Postgres + Migrations + Server)
├── scripts/                    # Operational maintenance scripts (reindex, backup, rollback)
├── setup_env.ps1               # Virtual environment setup script
└── web/                        # Web application gateway, admin/client HTML, rate limiting
```
