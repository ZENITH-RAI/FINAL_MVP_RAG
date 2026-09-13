"""
PostgreSQL Database Connection and Initialization with pgvector.
"""

from pathlib import Path
from typing import Optional

import psycopg2
from psycopg2.extensions import connection as PgConnection
from pgvector.psycopg2 import register_vector

try:
    from .config import DatabaseConfig
except ImportError:
    from config import DatabaseConfig


def get_connection(config: Optional[DatabaseConfig] = None) -> PgConnection:
    """Creates and returns a connection to the PostgreSQL database with pgvector registered."""
    cfg = config or DatabaseConfig.from_env()
    conn = psycopg2.connect(
        host=cfg.host,
        port=cfg.port,
        user=cfg.user,
        password=cfg.password,
        dbname=cfg.database,
    )
    # Register pgvector type handlers with psycopg2
    register_vector(conn)
    return conn


def init_db(config: Optional[DatabaseConfig] = None, schema_file: Optional[Path] = None) -> None:
    """
    Executes schema.sql against Ragstore database to enable vector extension,
    create document_chunks table, and build HNSW index.
    """
    cfg = config or DatabaseConfig.from_env()
    target_schema = schema_file or (Path(__file__).resolve().parent / "schema.sql")

    if not target_schema.exists():
        raise FileNotFoundError(f"Schema file not found at: {target_schema}")

    with open(target_schema, "r", encoding="utf-8") as f:
        sql_commands = f.read()

    conn = psycopg2.connect(
        host=cfg.host,
        port=cfg.port,
        user=cfg.user,
        password=cfg.password,
        dbname=cfg.database,
    )
    try:
        with conn.cursor() as cur:
            cur.execute(sql_commands)
        conn.commit()
        print(f"[SUCCESS] Executed schema.sql on database '{cfg.database}'.")
    finally:
        conn.close()
