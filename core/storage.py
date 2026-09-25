"""
Tenant-Isolated Secure Storage and Document Management Service.

Provides:
- Strict filename and path sanitization (path traversal defense, null byte rejection)
- Cryptographically safe server-controlled document ID generation
- Multi-tenant directory partitioning (stores/<tenant_id>/<stage>/<doc_id>.<ext>)
- Magic bytes PDF signature verification (%PDF-)
- Streaming upload size enforcement
- Path containment guarantees on read and deletion
"""

import logging
import os
from pathlib import Path
import re
import shutil
from typing import IO, List, Optional, Tuple
import uuid

from .config import get_config

logger = logging.getLogger("core.storage")

# Standard artifact stores in the RAG pipeline
KNOWN_STORE_TYPES = [
    ("pdf_store", ".pdf"),
    ("md_store", ".md"),
    ("chunks_store", ".json"),
    ("normalized_chunks_store", ".json"),
    ("enriched_chunks_store", ".json"),
    ("embed_store", ".json"),
    ("graph_store", ".json"),
]

# Safe identifier pattern: alphanumeric with hyphens and underscores
SAFE_SLUG_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
SAFE_DOC_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")


class StorageSecurityError(ValueError):
    """Base exception for storage security violations."""
    pass


class PathTraversalError(StorageSecurityError):
    """Raised when an illegal path traversal or directory escape is attempted."""
    pass


class InvalidFilenameError(StorageSecurityError):
    """Raised when an uploaded filename contains unsafe or forbidden characters."""
    pass


class InvalidPayloadError(StorageSecurityError):
    """Raised when an uploaded file fails content or MIME signature validation."""
    pass


class FileTooLargeError(StorageSecurityError):
    """Raised when an uploaded file exceeds the configured maximum upload size."""
    pass


class SuspiciousDocumentError(StorageSecurityError):
    """Raised when an uploaded document contains dangerous dynamic actions or exploit signatures."""
    pass


def validate_identifier(value: str, name: str = "identifier") -> str:
    """Validates that an identifier (tenant_id, doc_id) is a safe alphanumeric slug."""
    if not value or not isinstance(value, str):
        raise StorageSecurityError(f"{name} must be a non-empty string.")
    
    clean_val = value.strip()
    pattern = SAFE_DOC_ID_RE if name == "doc_id" else SAFE_SLUG_RE
    if not pattern.match(clean_val):
        raise StorageSecurityError(
            f"Invalid {name} '{clean_val}'. Must be 1-64 characters (alphanumeric, dashes, underscores)."
        )
    return clean_val


def validate_filename(filename: str) -> str:
    """
    Validates and sanitizes an uploaded filename.
    
    Rejects:
    - Path separators: '/' or '\\'
    - Windows drive prefixes: e.g. 'C:'
    - Directory traversal sequences: '..'
    - Null bytes: '\\0'
    - Unsafe ASCII control characters (< 32 or DEL 127)
    - Non-PDF extensions
    """
    if not filename or not isinstance(filename, str):
        raise InvalidFilenameError("Filename must be a non-empty string.")

    # 1. Reject null bytes
    if "\x00" in filename:
        raise InvalidFilenameError("Filename contains illegal null byte.")

    # 2. Reject control characters
    if any(ord(c) < 32 or ord(c) == 127 for c in filename):
        raise InvalidFilenameError("Filename contains illegal control characters.")

    # 3. Reject path separators and drive prefixes
    if "/" in filename or "\\" in filename or ":" in filename:
        raise PathTraversalError("Filename contains path separators or drive indicators.")

    # 4. Reject traversal sequences
    if ".." in filename:
        raise PathTraversalError("Filename contains illegal traversal sequence ('..').")

    # 5. Extract and validate extension
    clean = filename.strip()
    if not clean.lower().endswith(".pdf"):
        raise InvalidFilenameError("Only PDF documents (.pdf) are supported.")

    # 6. Reject filenames that are solely extensions or dots
    stem = clean[:-4].strip(". ")
    if not stem:
        raise InvalidFilenameError("Filename must contain a valid name before the extension.")

    return clean


def sanitize_display_filename(filename: str) -> str:
    """Extracts a safe, sanitized display version of the original filename."""
    if not filename:
        return "unnamed_document.pdf"
    # Take basename only
    base = os.path.basename(filename).replace("\\", "/").split("/")[-1]
    # Filter non-printable / control chars
    clean = "".join(c for c in base if c.isprintable() and c not in '<>:"/\\|?*')
    return clean.strip() or "unnamed_document.pdf"


def generate_document_id(prefix: str = "doc_") -> str:
    """Generates a cryptographically random, server-controlled unique document ID."""
    return f"{prefix}{uuid.uuid4().hex[:16]}"


DANGEROUS_PDF_TOKENS = [
    (b"/Launch", "Embedded launch action (/Launch)"),
    (b"/JavaScript", "Embedded JavaScript (/JavaScript)"),
    (b"/JS", "Embedded JavaScript (/JS)"),
    (b"/EmbeddedFiles", "Hidden embedded file payload (/EmbeddedFiles)"),
]


def scan_pdf_safety(content_bytes: bytes) -> None:
    """
    Scans PDF byte chunks for dangerous dynamic action vectors and malicious exploit tokens.
    Raises SuspiciousDocumentError if suspicious active content is identified.
    """
    if not content_bytes:
        return
    for token, desc in DANGEROUS_PDF_TOKENS:
        if token in content_bytes:
            raise SuspiciousDocumentError(
                f"Suspicious document rejected: contains disallowed active action vector '{desc}'."
            )


def validate_pdf_signature(header_bytes: bytes) -> bool:
    """
    Validates that file content begins with the PDF magic byte signature.
    Per PDF specification (ISO 32000-1), '%PDF-' must appear within the first 1024 bytes.
    """
    if not header_bytes or len(header_bytes) < 5:
        return False
    # Check first 1024 bytes for %PDF-
    probe = header_bytes[:1024]
    return b"%PDF-" in probe


class TenantStorageManager:
    """
    Manages tenant-partitioned document storage with path containment guarantees.
    Directory structure:
        <base_dir>/<tenant_id>/<store_type>/<doc_id>.<ext>
    """

    def __init__(self, base_dir: Optional[Path] = None):
        if base_dir:
            self.base_dir = Path(base_dir).resolve()
        else:
            self.base_dir = get_config().storage.stores_dir.resolve()

    def get_tenant_dir(self, tenant_id: str, create: bool = True) -> Path:
        """Returns the resolved root directory for a specific tenant."""
        safe_tenant = validate_identifier(tenant_id, name="tenant_id")
        tenant_path = (self.base_dir / safe_tenant).resolve()
        
        # Containment verification
        if not tenant_path.is_relative_to(self.base_dir):
            raise PathTraversalError(f"Tenant path escaped base directory: {tenant_path}")

        if create:
            tenant_path.mkdir(parents=True, exist_ok=True)
        return tenant_path

    def get_store_dir(self, tenant_id: str, store_type: str, create: bool = True) -> Path:
        """Returns the resolved directory for a specific store stage within a tenant partition."""
        tenant_dir = self.get_tenant_dir(tenant_id, create=create)
        safe_store = validate_identifier(store_type, name="store_type")
        store_path = (tenant_dir / safe_store).resolve()

        if not store_path.is_relative_to(tenant_dir):
            raise PathTraversalError(f"Store path escaped tenant directory: {store_path}")

        if create:
            store_path.mkdir(parents=True, exist_ok=True)
        return store_path

    def get_document_path(
        self,
        tenant_id: str,
        store_type: str,
        doc_id: str,
        extension: str,
        create_parent: bool = True,
    ) -> Path:
        """
        Resolves the absolute path for a document artifact under a tenant.
        Guarantees path containment within the tenant's store directory.
        """
        store_dir = self.get_store_dir(tenant_id, store_type, create=create_parent)
        safe_doc_id = validate_identifier(doc_id, name="doc_id")
        
        clean_ext = extension if extension.startswith(".") else f".{extension}"
        doc_file = (store_dir / f"{safe_doc_id}{clean_ext}").resolve()

        if not doc_file.is_relative_to(store_dir):
            raise PathTraversalError(f"Document file path escaped store directory: {doc_file}")

        return doc_file

    def save_upload_stream(
        self,
        file_obj: IO[bytes],
        tenant_id: str,
        doc_id: str,
        max_size_bytes: Optional[int] = None,
    ) -> Tuple[Path, int]:
        """
        Securely streams and saves an uploaded PDF into the tenant's pdf_store.
        
        Guarantees:
        - PDF magic bytes signature check on the first chunk.
        - Scans content for suspicious active exploit objects (/Launch, /JavaScript).
        - Strict maximum size enforcement without excess buffering.
        - Automatic cleanup of partial files if an error occurs.
        - File descriptor closure.
        """
        limit = max_size_bytes if max_size_bytes is not None else get_config().storage.max_upload_size_bytes
        dest_path = self.get_document_path(tenant_id, "pdf_store", doc_id, ".pdf", create_parent=True)

        bytes_written = 0
        chunk_size = 65536  # 64 KB chunks

        try:
            # Read first chunk to inspect signature
            first_chunk = file_obj.read(chunk_size)
            if not first_chunk:
                raise InvalidPayloadError("Uploaded file is empty (0 bytes).")

            if not validate_pdf_signature(first_chunk):
                raise InvalidPayloadError("Uploaded file signature does not match PDF format (%PDF-).")

            # Scan first chunk for suspicious exploit actions
            scan_pdf_safety(first_chunk)

            bytes_written += len(first_chunk)
            if bytes_written > limit:
                raise FileTooLargeError(
                    f"File exceeds maximum allowed upload size ({limit / (1024 * 1024):.1f} MB)."
                )

            with open(dest_path, "wb") as dest:
                dest.write(first_chunk)

                while True:
                    chunk = file_obj.read(chunk_size)
                    if not chunk:
                        break
                    # Scan chunk for suspicious exploit actions
                    scan_pdf_safety(chunk)

                    bytes_written += len(chunk)
                    if bytes_written > limit:
                        raise FileTooLargeError(
                            f"File exceeds maximum allowed upload size ({limit / (1024 * 1024):.1f} MB)."
                        )
                    dest.write(chunk)

            logger.info(
                f"[STORAGE] Stored uploaded document '{doc_id}' ({bytes_written} bytes) "
                f"for tenant '{tenant_id}'."
            )
            return dest_path, bytes_written

        except Exception:
            # Clean up partial destination file on any failure
            if dest_path.exists():
                try:
                    dest_path.unlink()
                except Exception as cleanup_err:
                    logger.warning(f"[STORAGE] Failed to remove partial file {dest_path}: {cleanup_err}")
            raise
        finally:
            try:
                file_obj.close()
            except Exception:
                pass

    def delete_document_artifacts(self, tenant_id: str, doc_id: str) -> List[str]:
        """
        Deletes all intermediate artifacts for a given document across all pipeline stores,
        strictly scoped to the tenant's partition.
        """
        safe_tenant = validate_identifier(tenant_id, name="tenant_id")
        safe_doc_id = validate_identifier(doc_id, name="doc_id")
        tenant_dir = self.get_tenant_dir(safe_tenant, create=False)

        if not tenant_dir.exists():
            return []

        removed: List[str] = []

        for store_type, ext in KNOWN_STORE_TYPES:
            store_dir = tenant_dir / store_type
            if not store_dir.exists():
                continue

            target_file = (store_dir / f"{safe_doc_id}{ext}").resolve()
            # Strict containment check before unlinking
            if target_file.is_relative_to(tenant_dir) and target_file.exists() and target_file.is_file():
                target_file.unlink()
                removed.append(f"{safe_tenant}/{store_type}/{safe_doc_id}{ext}")

            # Also check if a subdirectory named doc_id exists (e.g., chunk debug folders)
            sub_dir = (store_dir / safe_doc_id).resolve()
            if sub_dir.is_relative_to(tenant_dir) and sub_dir.exists() and sub_dir.is_dir():
                shutil.rmtree(sub_dir)
                removed.append(f"{safe_tenant}/{store_type}/{safe_doc_id}/")

        return removed


# Global storage manager singleton
_STORAGE_MANAGER: Optional[TenantStorageManager] = None


def get_storage_manager() -> TenantStorageManager:
    """Returns the central TenantStorageManager singleton."""
    global _STORAGE_MANAGER
    if _STORAGE_MANAGER is None:
        _STORAGE_MANAGER = TenantStorageManager()
    return _STORAGE_MANAGER
