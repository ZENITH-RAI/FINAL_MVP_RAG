"""
Core platform package providing central configuration, safe storage management,
and security utilities across all offline, online, and web components.
"""

from .config import (
    ConfigurationError,
    DatabaseConfig,
    GeminiConfig,
    Settings,
    StorageConfig,
    get_config,
    get_settings,
)
from .storage import (
    FileTooLargeError,
    InvalidFilenameError,
    InvalidPayloadError,
    PathTraversalError,
    StorageSecurityError,
    TenantStorageManager,
    generate_document_id,
    get_storage_manager,
    sanitize_display_filename,
    validate_filename,
    validate_identifier,
    validate_pdf_signature,
)
from .jobs import (
    IngestionJob,
    IngestionJobManager,
    JobStatus,
    JobStage,
    get_job_manager,
)
from .upload_guards import (
    MalwareScannerInterface,
    BuiltinSafetyScanner,
    ClamAVScanner,
    get_malware_scanner,
    validate_pdf_upload,
    scan_file_security,
    run_parser_with_timeout,
)
from .lifecycle import (
    DocumentState,
    validate_state_transition,
    is_retrievable_state,
)

__all__ = [
    "ConfigurationError",
    "DatabaseConfig",
    "GeminiConfig",
    "StorageConfig",
    "Settings",
    "get_config",
    "get_settings",
    "FileTooLargeError",
    "InvalidFilenameError",
    "InvalidPayloadError",
    "PathTraversalError",
    "StorageSecurityError",
    "TenantStorageManager",
    "generate_document_id",
    "get_storage_manager",
    "sanitize_display_filename",
    "validate_filename",
    "validate_identifier",
    "validate_pdf_signature",
    "IngestionJob",
    "IngestionJobManager",
    "JobStatus",
    "JobStage",
    "get_job_manager",
    "MalwareScannerInterface",
    "BuiltinSafetyScanner",
    "ClamAVScanner",
    "get_malware_scanner",
    "validate_pdf_upload",
    "scan_file_security",
    "run_parser_with_timeout",
    "DocumentState",
    "validate_state_transition",
    "is_retrievable_state",
]
