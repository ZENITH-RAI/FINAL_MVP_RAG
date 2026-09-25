"""
Custom exception hierarchy for the Document Ingestion module.
"""


class IngestionError(Exception):
    """Base exception for all document ingestion errors."""
    pass


class DocumentNotFoundError(IngestionError, FileNotFoundError):
    """Raised when the specified document file cannot be found or is not accessible."""
    pass


class UnsupportedDocumentError(IngestionError, ValueError):
    """Raised when the document file format is unsupported by the ingestion pipeline."""
    pass


class DocumentProcessingError(IngestionError, RuntimeError):
    """Raised when an error occurs during parsing, OCR, or structural extraction."""
    pass


class EmptyDocumentError(IngestionError, ValueError):
    """Raised when a document is empty or yields no usable textual/structural content."""
    pass
