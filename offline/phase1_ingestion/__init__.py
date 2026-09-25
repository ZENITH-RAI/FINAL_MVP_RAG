"""
Phase 1: Document Ingestion, Parsing, and Normalization Package.
"""

from .ingestion import *
from .ingestion import ingestion, IngestionConfig, get_converter

# Attach IngestionConfig and get_converter to ingestion function for dual module/function compatibility
try:
    ingestion.IngestionConfig = IngestionConfig
    ingestion.get_converter = get_converter
    ingestion.ingestion = ingestion
except Exception:
    pass

__all__ = ["ingestion", "IngestionConfig", "get_converter"]
