# ==============================================================================
# Enterprise Multi-Tenant RAG - Production Dockerfile
# Base: Python 3.10 Slim with non-root security & pgvector compatibility
# ==============================================================================

FROM python:3.10-slim AS builder

WORKDIR /build

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install build dependencies for C-extensions (asyncpg, psycopg2, tokenizers)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements.lock* ./

# Install dependencies into user directory (using lockfile for hermetic reproducible builds)
RUN if [ -f requirements.lock ]; then \
        pip install --user --no-warn-script-location -r requirements.lock; \
    else \
        pip install --user --no-warn-script-location -r requirements.txt; \
    fi


# ==============================================================================
# Final Runtime Stage
# ==============================================================================
FROM python:3.10-slim AS runner

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH=/home/raguser/.local/bin:$PATH

# Install minimal runtime dependencies (curl for probes, libpq5 for Postgres)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libpq5 \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged system user and group
RUN groupadd -g 10001 raggroup && \
    useradd -u 10001 -g raggroup -s /bin/bash -m raguser

# Copy installed Python packages from builder stage
COPY --from=builder --chown=raguser:raggroup /root/.local /home/raguser/.local

# Pre-create data directories with appropriate permissions
RUN mkdir -p /app/offline/stores/pdf_store \
             /app/offline/stores/chunks_store \
             /app/offline/stores/embed_store \
             /app/evaluation/datasets \
             /app/evaluation/reports \
    && chown -R raguser:raggroup /app

# Copy application source code
COPY --chown=raguser:raggroup . /app

# Switch to non-root user
USER raguser

# Expose ports for Phase 10 API (8001) and Web Dashboard (8000)
EXPOSE 8001 8000

# Health check using the liveness endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8001/health/live || exit 1

# Default command launches Phase 10 Online Streaming API
CMD ["uvicorn", "online.phase10.api:app", "--host", "0.0.0.0", "--port", "8001"]
