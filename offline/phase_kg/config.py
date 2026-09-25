"""
Configuration for Knowledge Graph extraction and storage.
"""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional
import dotenv

_WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if (_WORKSPACE_DIR / ".env").exists():
    dotenv.load_dotenv(_WORKSPACE_DIR / ".env")


@dataclass
class KGExtractionConfig:
    """Configuration for Knowledge Graph Entity & Relation Extraction."""
    model_name: str = os.getenv("KG_EXTRACTION_MODEL", "gemini-3-flash-preview")
    fallback_model_name: str = "gemini-flash-lite-latest"
    temperature: float = 0.0
    max_retries: int = 3
    retry_delay: float = 2.0
    timeout_seconds: float = 30.0
    rate_limit_delay: float = 0.5
    max_entities_per_chunk: int = 15
    max_relations_per_chunk: int = 20
    api_key: Optional[str] = None
