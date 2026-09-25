"""
PostgreSQL Database Connection and Initialization with pgvector.
"""

from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional

import psycopg2
from psycopg2.extensions import connection as PgConnection
from pgvector.psycopg2 import register_vector

try:
    from .config import DatabaseConfig
except ImportError:
    from config import DatabaseConfig


def set_connection_tenant_context(
    conn: PgConnection,
    tenant_id: Optional[str] = None,
    is_platform_admin: bool = False,
) -> None:
    """Sets PostgreSQL Row-Level Security (RLS) session parameters on a psycopg2 connection."""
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


def reset_connection_tenant_context(conn: PgConnection) -> None:
    """Safely clears PostgreSQL session tenant and admin parameters on a psycopg2 connection."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT set_config('app.current_tenant', '', false), "
                "set_config('app.is_platform_admin', 'false', false), "
                "set_config('app.is_admin', 'false', false);"
            )
    except Exception:
        pass


@contextmanager
def scoped_psycopg2_tenant(
    conn: PgConnection,
    tenant_id: Optional[str] = None,
    is_platform_admin: bool = False,
) -> Generator[PgConnection, None, None]:
    """Context manager setting and resetting PostgreSQL RLS parameters for a psycopg2 connection."""
    set_connection_tenant_context(conn, tenant_id=tenant_id, is_platform_admin=is_platform_admin)
    try:
        yield conn
    finally:
        reset_connection_tenant_context(conn)


def get_connection(
    config: Optional[DatabaseConfig] = None,
    tenant_id: Optional[str] = None,
    is_platform_admin: bool = False,
) -> PgConnection:
    """
    Creates and returns a connection to the PostgreSQL database with pgvector registered
    and Row-Level Security (RLS) tenant context safely initialized.
    """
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
    if tenant_id or is_platform_admin:
        set_connection_tenant_context(conn, tenant_id=tenant_id, is_platform_admin=is_platform_admin)
    return conn


def init_db(config: Optional[DatabaseConfig] = None, schema_file: Optional[Path] = None) -> None:
    """
    Applies versioned migrations to Ragstore database to enable vector extension,
    create document_chunks table, knowledge graph, cache, session, and feedback tables.
    """
    cfg = config or DatabaseConfig.from_env()

    conn = psycopg2.connect(
        host=cfg.host,
        port=cfg.port,
        user=cfg.user,
        password=cfg.password,
        dbname=cfg.database,
    )
    try:
        if schema_file is not None:
            if not schema_file.exists():
                raise FileNotFoundError(f"Schema file not found at: {schema_file}")
            with open(schema_file, "r", encoding="utf-8") as f:
                sql_commands = f.read()
            with conn.cursor() as cur:
                cur.execute(sql_commands)
            conn.commit()
            print(f"[SUCCESS] Executed {schema_file.name} on database '{cfg.database}'.")
        else:
            try:
                from migrations.runner import apply_migrations
                applied = apply_migrations(conn)
                if applied:
                    print(f"[SUCCESS] Applied migrations {applied} on database '{cfg.database}'.")
                else:
                    print(f"[INFO] Database '{cfg.database}' schema is already up to date.")
            except Exception as mig_err:
                print(f"[WARNING] Migration runner failed ({mig_err}), falling back to direct schema.sql execution...")
                target_schema = Path(__file__).resolve().parent / "schema.sql"
                if target_schema.exists():
                    with open(target_schema, "r", encoding="utf-8") as f:
                        sql_commands = f.read()
                    with conn.cursor() as cur:
                        cur.execute(sql_commands)
                    conn.commit()
                    print(f"[SUCCESS] Executed schema.sql on database '{cfg.database}'.")
    finally:
        conn.close()
