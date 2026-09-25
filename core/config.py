"""
Central Configuration Module for Multi-Tenant Enterprise RAG Platform.

Unifies environment variables and credentials across:
- Web API endpoints (FastAPI)
- Online processing (Phases 7, 8, 9, 10, Semantic Cache)
- Offline ingestion (Phases 1-6, Knowledge Graph)
- PostgreSQL / pgvector connection pools

Security Guarantees:
- Database passwords and API keys MUST be provided via environment variables.
- Insecure fallback passwords (such as 'zenith123' or 'postgres') are strictly rejected.
- Startup configuration validation fails closed on missing credentials.
"""

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
from enum import Enum
from typing import Any, Dict, List, Optional, Set
import dotenv

logger = logging.getLogger("core.config")


class AppEnvironment(str, Enum):
    """Execution environment tiers."""
    DEVELOPMENT = "development"
    TEST = "test"
    STAGING = "staging"
    PRODUCTION = "production"

    @classmethod
    def from_str(cls, val: Optional[str]) -> "AppEnvironment":
        if not val:
            return cls.DEVELOPMENT
        v = val.strip().lower()
        if v in ("prod", "production"):
            return cls.PRODUCTION
        if v in ("stage", "staging"):
            return cls.STAGING
        if v in ("test", "testing"):
            return cls.TEST
        return cls.DEVELOPMENT


# Project root resolution
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OFFLINE_DIR = PROJECT_ROOT / "offline"

# Candidate paths for loading .env files safely
_ENV_CANDIDATES = [
    PROJECT_ROOT / ".env",
    OFFLINE_DIR / ".env",
    Path.cwd() / ".env",
]

for p in _ENV_CANDIDATES:
    if p.exists():
        dotenv.load_dotenv(dotenv_path=p, override=False)


class ConfigurationError(ValueError):
    """Raised when critical configuration is missing, insecure, or invalid."""
    pass


# Disallowed insecure default passwords
INSECURE_PASSWORDS: Set[str] = {
    "zenith123",
    "postgres",
    "password",
    "admin",
    "root",
    "123456",
    "zenithadmin2026!",
}

# Known placeholder strings that must be rejected in production
FORBIDDEN_PLACEHOLDERS: Set[str] = {
    "your_gemini_api_key_here",
    "your_strong_postgres_password_here",
    "admin_secret_token_change_in_production_32char_minimum",
    "change_in_production",
    "placeholder",
    "default_jwt_secret_change_in_production",
    "secret",
}


@dataclass
class DatabaseConfig:
    """PostgreSQL and pgvector database connection parameters."""
    host: str = field(default_factory=lambda: os.getenv("POSTGRES_HOST", "localhost"))
    port: int = field(default_factory=lambda: int(os.getenv("POSTGRES_PORT", 5432)))
    user: str = field(default_factory=lambda: os.getenv("POSTGRES_USER", "postgres"))
    password: str = field(default_factory=lambda: os.getenv("POSTGRES_PASSWORD", ""))
    database: str = field(default_factory=lambda: os.getenv("POSTGRES_DB", "Ragstore"))
    vector_dimension: int = field(default_factory=lambda: int(os.getenv("VECTOR_DIMENSION", 768)))
    min_pool_size: int = field(default_factory=lambda: int(os.getenv("POSTGRES_MIN_POOL", 2)))
    max_pool_size: int = field(default_factory=lambda: int(os.getenv("POSTGRES_MAX_POOL", 20)))
    command_timeout: float = 15.0

    def get_connection_kwargs(self) -> Dict[str, Any]:
        """Returns keyword arguments suitable for psycopg2.connect or asyncpg."""
        return {
            "host": self.host,
            "port": self.port,
            "user": self.user,
            "password": self.password,
            "dbname": self.database,
        }

    def get_connection_string(self) -> str:
        """Returns standard PostgreSQL connection URI string."""
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"

    @classmethod
    def from_env(cls) -> "DatabaseConfig":
        return cls()


@dataclass
class GeminiConfig:
    """Google Gemini LLM and Embedding API credentials and model configurations."""
    api_key: Optional[str] = field(default_factory=lambda: os.getenv("GEMINI_API_KEY"))
    embedding_model: str = field(default_factory=lambda: os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001"))
    embedding_dimension: int = 768
    generation_model: str = field(default_factory=lambda: os.getenv("GEMINI_GENERATION_MODEL", "gemini-3-flash-preview"))
    fallback_model: str = "gemini-flash-lite-latest"


@dataclass
class StorageConfig:
    """Document storage, local cache, and upload limit configurations."""
    stores_dir: Path = field(default_factory=lambda: Path(os.getenv("STORES_DIR", str(OFFLINE_DIR / "stores"))).resolve())
    max_upload_size_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_SIZE_MB", 50)))
    
    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


@dataclass
class AuthConfig:
    """Authentication and multi-tenant security keys."""
    admin_api_key: Optional[str] = field(default_factory=lambda: os.getenv("RAG_ADMIN_API_KEY"))
    tenant_api_keys: Dict[str, Any] = field(default_factory=dict)
    jwt_secret: Optional[str] = field(default_factory=lambda: os.getenv("RAG_JWT_SECRET", os.getenv("JWT_SECRET_KEY")))
    api_auth_enabled: bool = field(default_factory=lambda: os.getenv("API_AUTH_ENABLED", "true").lower() in ("true", "1", "yes"))
    dev_bypass: bool = field(default_factory=lambda: os.getenv("RAG_AUTH_DEV_BYPASS", "false").lower() in ("true", "1", "yes"))
    dev_default_tenant: str = field(default_factory=lambda: os.getenv("RAG_DEV_DEFAULT_TENANT", "nepal_ai_corp"))

    def __post_init__(self):
        raw_keys = os.getenv("RAG_TENANT_API_KEYS")
        if raw_keys:
            try:
                self.tenant_api_keys = json.loads(raw_keys)
            except Exception:
                # Comma-separated fallback "key1:tenantA,key2:tenantB"
                parsed = {}
                for pair in raw_keys.split(","):
                    if ":" in pair:
                        k, v = pair.split(":", 1)
                        parsed[k.strip()] = v.strip()
                self.tenant_api_keys = parsed


@dataclass
class RetrievalSettings:
    """Hybrid retrieval and fusion engine tuning parameters."""
    top_k: int = field(default_factory=lambda: int(os.getenv("RETRIEVAL_TOP_K", "20")))
    candidate_pool_size: int = field(default_factory=lambda: int(os.getenv("RETRIEVAL_CANDIDATE_POOL_SIZE", "50")))
    hnsw_ef_search: int = field(default_factory=lambda: int(os.getenv("HNSW_EF_SEARCH", "120")))
    hnsw_overfetch_factor: int = field(default_factory=lambda: int(os.getenv("HNSW_OVERFETCH_FACTOR", "2")))
    hnsw_iterative_scan: str = field(default_factory=lambda: os.getenv("HNSW_ITERATIVE_SCAN", "auto"))
    rrf_k: int = field(default_factory=lambda: int(os.getenv("RRF_K", "60")))
    dense_weight: float = field(default_factory=lambda: float(os.getenv("DENSE_CHANNEL_WEIGHT", "1.0")))
    sparse_weight: float = field(default_factory=lambda: float(os.getenv("SPARSE_CHANNEL_WEIGHT", "1.0")))
    graph_weight: float = field(default_factory=lambda: float(os.getenv("GRAPH_CHANNEL_WEIGHT", "1.0")))
    fts_language: str = field(default_factory=lambda: os.getenv("FTS_LANGUAGE", "english"))
    filter_fallback_policy: str = field(default_factory=lambda: os.getenv("FILTER_FALLBACK_POLICY", "relax_metadata_keep_tenant"))
    min_expected_candidates: int = field(default_factory=lambda: int(os.getenv("MIN_EXPECTED_CANDIDATES", "2")))


@dataclass
class Settings:
    """Unified application settings."""
    db: DatabaseConfig = field(default_factory=DatabaseConfig)
    gemini: GeminiConfig = field(default_factory=GeminiConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    auth: AuthConfig = field(default_factory=AuthConfig)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)

    @property
    def environment(self) -> AppEnvironment:
        return AppEnvironment.from_str(os.getenv("ENVIRONMENT"))

    def validate_for_environment(self, target_env: Optional[AppEnvironment] = None) -> None:
        """
        Enforces strict environment-specific validation.
        Production and staging fail closed on insecure or default values.
        """
        env = target_env or self.environment
        errors: List[str] = []

        if env in (AppEnvironment.PRODUCTION, AppEnvironment.STAGING):
            # 1. DB password validation
            pw = (self.db.password or "").strip()
            if not pw:
                errors.append(f"POSTGRES_PASSWORD is required in {env.value}.")
            elif pw.lower() in INSECURE_PASSWORDS or len(pw) < 8:
                errors.append(f"POSTGRES_PASSWORD in {env.value} cannot use default or weak passwords (< 8 chars).")

            # 2. Gemini API Key validation
            key = (self.gemini.api_key or "").strip()
            if not key or key.lower() in FORBIDDEN_PLACEHOLDERS:
                errors.append(f"GEMINI_API_KEY is required and cannot be a placeholder in {env.value}.")

            # 3. Auth and JWT validation
            if not self.auth.jwt_secret or self.auth.jwt_secret.lower() in FORBIDDEN_PLACEHOLDERS:
                errors.append(f"RAG_JWT_SECRET is required and cannot be a placeholder in {env.value}.")
            elif len(self.auth.jwt_secret) < 32:
                errors.append(f"RAG_JWT_SECRET in {env.value} must be at least 32 characters long.")

            if not self.auth.api_auth_enabled:
                errors.append(f"API_AUTH_ENABLED must be true in {env.value}.")

            if self.auth.dev_bypass:
                errors.append(f"API_AUTH_DEV_BYPASS is strictly prohibited in {env.value}.")

            # 4. Debug flags
            debug_flag = os.getenv("DEBUG", "").lower() in ("1", "true", "yes")
            if debug_flag and env == AppEnvironment.PRODUCTION:
                errors.append("DEBUG mode must be disabled in production.")

        if errors:
            err_msg = " | ".join(errors)
            logger.error(f"[{env.value.upper()}_CONFIG_VALIDATION_FAILURE] {err_msg}")
            raise ConfigurationError(f"{env.value.capitalize()} configuration validation failed: {err_msg}")

    def validate(
        self,
        require_db: bool = False,
        require_gemini: bool = False,
        require_auth: bool = False,
    ) -> None:
        """
        Validates configuration and fails closed on missing or insecure values.
        Automatically triggers validate_for_environment when in production or staging.
        """
        if self.environment in (AppEnvironment.PRODUCTION, AppEnvironment.STAGING):
            self.validate_for_environment(self.environment)
            return

        errors: List[str] = []

        # 1. Database validation
        if require_db:
            pw = (self.db.password or "").strip()
            if not pw:
                errors.append(
                    "POSTGRES_PASSWORD environment variable is missing or empty. "
                    "Database passwords must be configured explicitly in environment."
                )
            elif pw.lower() in INSECURE_PASSWORDS:
                errors.append(
                    f"POSTGRES_PASSWORD uses an insecure known default ('{pw}'). "
                    "This password is rejected. Set a strong password in your environment."
                )

        # 2. Gemini validation
        if require_gemini:
            key = (self.gemini.api_key or "").strip()
            if not key or key.lower() in FORBIDDEN_PLACEHOLDERS:
                errors.append(
                    "GEMINI_API_KEY environment variable is missing, empty, or placeholder. "
                    "A valid Gemini API key is required for LLM and embedding operations."
                )

        # 3. Auth validation
        if require_auth and not self.auth.dev_bypass:
            if not self.auth.admin_api_key and not self.auth.tenant_api_keys:
                errors.append(
                    "Authentication is enabled, but neither RAG_ADMIN_API_KEY nor "
                    "RAG_TENANT_API_KEYS are configured."
                )
            if not self.auth.jwt_secret:
                errors.append("RAG_JWT_SECRET must be configured.")

        if errors:
            err_msg = " | ".join(errors)
            logger.error(f"[CONFIG_VALIDATION_FAILURE] {err_msg}")
            raise ConfigurationError(f"Configuration validation failed: {err_msg}")


# Global settings singleton
_SETTINGS_INSTANCE: Optional[Settings] = None


def get_config(reload: bool = False) -> Settings:
    """Returns the central Settings singleton, reloading if requested."""
    global _SETTINGS_INSTANCE
    if _SETTINGS_INSTANCE is None or reload:
        # Re-read candidate .envs if reload is requested
        if reload:
            for p in _ENV_CANDIDATES:
                if p.exists():
                    dotenv.load_dotenv(dotenv_path=p, override=True)
        _SETTINGS_INSTANCE = Settings()
    return _SETTINGS_INSTANCE


def get_settings(reload: bool = False) -> Settings:
    """Alias for get_config()."""
    return get_config(reload=reload)
