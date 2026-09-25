"""
Master Dynamic Controls for All Offline RAG Pipeline Phases.

Allows modifying, validating, saving, and loading all configurable hyperparameters,
token limits, model selections, batch sizes, and thresholds across Phases 1 to 5.
"""

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class Phase1Controls:
    """Controls and settings for Phase 1: Document Ingestion & Parsing."""
    parser_engine: str = "docling"                       # "docling" (vision layout) or "pymupdf"
    fallback_engine: str = "pymupdf"                     # Fast text fallback
    page_marker_template: str = "<!-- page: {page_no} -->"
    table_output_format: str = "markdown"                # "markdown", "html", or "csv"
    supported_extensions: List[str] = field(
        default_factory=lambda: [".pdf", ".docx", ".png", ".jpg", ".jpeg"]
    )
    do_ocr: bool = True                                  # Perform OCR on scanned/image pages
    preserve_images: bool = False                        # Whether to extract and save inline images
    input_dir: str = "stores/pdf_store"
    output_dir: str = "stores/md_store"


@dataclass
class Phase2Controls:
    """Controls and settings for Phase 2: Semantic & Recursive Chunking."""
    chunk_size: int = 1000                               # Target characters per chunk (~250 tokens)
    chunk_overlap: int = 150                             # Overlap between consecutive chunks (~15%)
    separators: List[str] = field(
        default_factory=lambda: ["\n\n", "\n", ". ", " "]
    )
    headers_to_split_on: List[List[str]] = field(
        default_factory=lambda: [
            ["#", "Header 1"],
            ["##", "Header 2"],
            ["###", "Header 3"],
        ]
    )
    keep_separator: bool = True                          # Keep split separators with chunks
    protect_tables: bool = True                          # Keep markdown tables intact inside chunks
    input_dir: str = "stores/md_store"
    output_dir: str = "stores/chunks_store"


@dataclass
class Phase2_5Controls:
    """Controls and settings for Phase 2.5: Semantic Extraction & Normalization."""
    model_name: str = "gemini-3-flash-preview"            # Gemini normalization model
    temperature: float = 0.0                             # Strictly deterministic
    min_length_ratio: float = 0.70                       # Revert if text compresses by >30%
    max_length_ratio: float = 1.30                       # Revert if text expands by >30%
    strict_numeric_preservation: bool = True             # Revert if any number/percentage is lost
    strict_table_preservation: bool = True               # Revert if table structure is damaged
    max_retries: int = 3
    initial_backoff: float = 2.0                         # Seconds
    max_backoff: float = 30.0
    input_dir: str = "stores/chunks_store"
    output_dir: str = "stores/normalized_chunks_store"


@dataclass
class Phase3Controls:
    """Controls and settings for Phase 3: Metadata Enrichment."""
    tokenizer_encoding: str = "cl100k_base"              # tiktoken encoding (OpenAI/Gemini standard)
    extract_page_span: bool = True                       # Extract start and end page numbers
    extract_table_metadata: bool = True                  # Table name, caption, rows, columns
    extract_headings_path: bool = True                   # Breadcrumb trail of section hierarchy
    detect_reference_sections: bool = True               # Flag bibliography/references chunks
    include_neighbor_pointers: bool = True               # Attach prev_chunk_id and next_chunk_id
    input_dir: str = "stores/normalized_chunks_store"    # Falls back to stores/chunks_store if empty
    output_dir: str = "stores/enriched_chunks_store"


@dataclass
class Phase4Controls:
    """Controls and settings for Phase 4: Vector Embedding."""
    embedding_model: str = "gemini-embedding-001"        # Verified active Gemini embedding model
    embedding_dimension: int = 768                       # Matryoshka MRL reduction (or 3072 full)
    document_task_type: str = "RETRIEVAL_DOCUMENT"       # Task type for document chunks
    query_task_type: str = "RETRIEVAL_QUERY"             # Task type for search queries
    batch_size: int = 20                                 # Chunks per single network API call
    normalize_vectors: bool = False                      # L2 normalize vectors
    max_retries: int = 5
    initial_backoff: float = 2.0                         # Seconds
    max_backoff: float = 60.0
    rate_limit_delay: float = 0.5                        # Inter-batch pause to prevent 429 RPM ceiling
    input_dir: str = "stores/enriched_chunks_store"
    output_dir: str = "stores/embed_store"


@dataclass
class Phase5Controls:
    """Controls and settings for Phase 5: Vector Storage & PostgreSQL."""
    database_engine: str = "postgresql"                  # "postgresql" with pgvector
    database_name: str = "Ragstore"
    table_name: str = "document_chunks"
    vector_dimension: int = 768                          # MUST match Phase 4 embedding_dimension!
    distance_metric: str = "vector_cosine_ops"           # Cosine distance (<=>)
    index_type: str = "hnsw"                             # HNSW proximity graph
    hnsw_m: int = 16                                     # Max outgoing connections per node
    hnsw_ef_construction: int = 64                       # Build exploration depth
    search_top_k: int = 3                                # Default retrieval limit
    similarity_threshold: float = 0.75                   # Minimum cosine similarity cutoff
    default_tenant_id: str = "nepal_ai_corp"             # Multi-tenant isolation scope
    enable_transaction_rollback: bool = True             # Atomic rollback on mid-batch failure
    enable_idempotent_upsert: bool = True                # ON CONFLICT DO UPDATE
    input_dir: str = "stores/embed_store"


@dataclass
class PipelineController:
    """
    Master Controller managing configurations across all offline phases.
    """
    phase1: Phase1Controls = field(default_factory=Phase1Controls)
    phase2: Phase2Controls = field(default_factory=Phase2Controls)
    phase2_5: Phase2_5Controls = field(default_factory=Phase2_5Controls)
    phase3: Phase3Controls = field(default_factory=Phase3Controls)
    phase4: Phase4Controls = field(default_factory=Phase4Controls)
    phase5: Phase5Controls = field(default_factory=Phase5Controls)

    def validate_cross_phase_constraints(self) -> List[str]:
        """
        Validates cross-phase architectural compatibility.
        Returns a list of error messages, or empty list if valid.
        """
        errors = []
        # Constraint 1: Storage vector dimension MUST equal Embedding dimension
        if self.phase4.embedding_dimension != self.phase5.vector_dimension:
            errors.append(
                f"Dimension Mismatch: Phase 4 embedding_dimension ({self.phase4.embedding_dimension}) "
                f"does not match Phase 5 storage vector_dimension ({self.phase5.vector_dimension})!"
            )
        # Constraint 2: Chunk overlap cannot exceed chunk size
        if self.phase2.chunk_overlap >= self.phase2.chunk_size:
            errors.append(
                f"Invalid Chunking: chunk_overlap ({self.phase2.chunk_overlap}) "
                f"cannot be >= chunk_size ({self.phase2.chunk_size})!"
            )
        return errors

    def to_dict(self) -> Dict[str, Any]:
        """Converts entire pipeline configuration to a nested dictionary."""
        return asdict(self)

    def save_to_json(self, file_path: str) -> None:
        """Saves current configuration to a JSON file."""
        errors = self.validate_cross_phase_constraints()
        if errors:
            raise ValueError(f"Configuration validation failed: {'; '.join(errors)}")

        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"[SUCCESS] Pipeline controls saved to: {path}")

    @classmethod
    def load_from_json(cls, file_path: str) -> "PipelineController":
        """Loads configuration from a JSON file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        controller = cls(
            phase1=Phase1Controls(**data.get("phase1", {})),
            phase2=Phase2Controls(**data.get("phase2", {})),
            phase2_5=Phase2_5Controls(**data.get("phase2_5", {})),
            phase3=Phase3Controls(**data.get("phase3", {})),
            phase4=Phase4Controls(**data.get("phase4", {})),
            phase5=Phase5Controls(**data.get("phase5", {})),
        )

        errors = controller.validate_cross_phase_constraints()
        if errors:
            raise ValueError(f"Loaded configuration is invalid: {'; '.join(errors)}")

        return controller
