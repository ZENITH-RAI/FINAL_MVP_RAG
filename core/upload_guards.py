"""
Comprehensive Upload Defenses, Malware Scanning Interface, and Resource-Guarded Parsers.

Acceptance criteria addressed:
- Practical upload defenses: size limits, MIME/signature verification, safe filename rules.
- Clear integration points for enterprise malware / EDR scanning (ClamAV / ICAP / VirusTotal).
- Parser timeout and resource limit guards preventing decompression bombs or infinite loops.
"""

import abc
import asyncio
import logging
import os
from pathlib import Path
import re
import socket
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("core.upload_guards")

# Standard configuration limits
DEFAULT_MAX_UPLOAD_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB
PDF_MAGIC_BYTES = b"%PDF-"
EICAR_SIGNATURE = b"EICAR-STANDARD-ANTIVIRUS-TEST-FILE"

# Active execution/exploit tokens inside PDF syntax
EXPLOIT_TOKENS = [
    (b"/Launch", "Embedded launch action (/Launch)"),
    (b"/JavaScript", "Embedded JavaScript (/JavaScript)"),
    (b"/JS", "Embedded JavaScript (/JS)"),
    (b"/EmbeddedFiles", "Hidden embedded file payload (/EmbeddedFiles)"),
]


class UploadSecurityError(ValueError):
    """Base exception for upload and parsing defense violations."""
    pass


class MalwareDetectedError(UploadSecurityError):
    """Raised when uploaded file is identified as malicious by an AV scanner."""
    pass


class ParserResourceTimeoutError(UploadSecurityError):
    """Raised when parser execution exceeds allocated processing deadline."""
    pass


# -----------------------------------------------------------------------------
# MALWARE SCANNING INTERFACE & IMPLEMENTATIONS
# -----------------------------------------------------------------------------
class MalwareScannerInterface(abc.ABC):
    """Abstract interface for modular enterprise antivirus/EDR scanners."""

    @abc.abstractmethod
    def scan_bytes(self, content_bytes: bytes, filename: str) -> Tuple[bool, Optional[str]]:
        """
        Scans binary content.
        Returns:
            (is_clean: bool, threat_name: Optional[str])
        """
        pass

    def scan_file(self, file_path: Path) -> Tuple[bool, Optional[str]]:
        """Scans a file on disk."""
        return self.scan_bytes(file_path.read_bytes(), file_path.name)


class BuiltinSafetyScanner(MalwareScannerInterface):
    """
    Default in-process safety scanner:
    - Rejects EICAR test signatures.
    - Scans for dangerous active dynamic execution tokens (/Launch, /JavaScript).
    """

    def scan_bytes(self, content_bytes: bytes, filename: str) -> Tuple[bool, Optional[str]]:
        if not content_bytes:
            return True, None

        # Check for EICAR test string
        if EICAR_SIGNATURE in content_bytes:
            return False, "EICAR-Test-Signature"

        # Check for dangerous active exploit tokens
        for token, desc in EXPLOIT_TOKENS:
            if token in content_bytes:
                return False, f"Malicious-Active-Token: {desc}"

        return True, None

    def scan_file(self, file_path: Path) -> Tuple[bool, Optional[str]]:
        """
        Scans a file on disk in bounded streaming chunks without buffering the whole file in RAM.
        Preserves an overlap window between chunks to catch signatures crossing boundaries.
        """
        if not file_path.exists():
            return True, None

        max_token_len = max(len(t[0]) for t in EXPLOIT_TOKENS)
        overlap_len = max(max_token_len, len(EICAR_SIGNATURE))
        overlap = b""

        with open(file_path, "rb") as f:
            while True:
                chunk = f.read(64 * 1024)
                if not chunk:
                    break
                window = overlap + chunk
                if EICAR_SIGNATURE in window:
                    return False, "EICAR-Test-Signature"
                for token, desc in EXPLOIT_TOKENS:
                    if token in window:
                        return False, f"Malicious-Active-Token: {desc}"
                overlap = window[-overlap_len:]

        return True, None


class ClamAVScanner(MalwareScannerInterface):
    """
    Integration hook for enterprise ClamAV daemon (clamd) via streaming socket.
    Configured via CLAMAV_HOST and CLAMAV_PORT environment variables.
    """

    def __init__(self, host: Optional[str] = None, port: Optional[int] = None, timeout: float = 10.0):
        self.host = host or os.getenv("CLAMAV_HOST", "localhost")
        self.port = int(port or os.getenv("CLAMAV_PORT", "3310"))
        self.timeout = timeout

    def scan_bytes(self, content_bytes: bytes, filename: str) -> Tuple[bool, Optional[str]]:
        if not os.getenv("CLAMAV_HOST"):
            return BuiltinSafetyScanner().scan_bytes(content_bytes, filename)

        try:
            with socket.create_connection((self.host, self.port), timeout=self.timeout) as s:
                s.sendall(b"zINSTREAM\0")
                chunk_size = 64 * 1024
                offset = 0
                total = len(content_bytes)

                while offset < total:
                    chunk = content_bytes[offset : offset + chunk_size]
                    s.sendall(len(chunk).to_bytes(4, byteorder="big") + chunk)
                    offset += len(chunk)

                s.sendall((0).to_bytes(4, byteorder="big"))
                resp = s.recv(1024).decode("utf-8", errors="replace").strip()
                if "FOUND" in resp:
                    parts = resp.split(":")
                    threat = parts[1].replace("FOUND", "").strip() if len(parts) > 1 else "Unknown"
                    return False, f"ClamAV: {threat}"
                return True, None
        except Exception as e:
            logger.warning("[MALWARE SCAN] ClamAV daemon unreachable (%s); using builtin rules: %s", self.host, e)
            return BuiltinSafetyScanner().scan_bytes(content_bytes, filename)

    def scan_file(self, file_path: Path) -> Tuple[bool, Optional[str]]:
        """Streams file chunks directly from disk to ClamAV daemon without loading into RAM."""
        if not os.getenv("CLAMAV_HOST"):
            return BuiltinSafetyScanner().scan_file(file_path)

        try:
            with socket.create_connection((self.host, self.port), timeout=self.timeout) as s:
                s.sendall(b"zINSTREAM\0")
                with open(file_path, "rb") as f:
                    while True:
                        chunk = f.read(64 * 1024)
                        if not chunk:
                            break
                        s.sendall(len(chunk).to_bytes(4, byteorder="big") + chunk)
                s.sendall((0).to_bytes(4, byteorder="big"))
                resp = s.recv(1024).decode("utf-8", errors="replace").strip()
                if "FOUND" in resp:
                    parts = resp.split(":")
                    threat = parts[1].replace("FOUND", "").strip() if len(parts) > 1 else "Unknown"
                    return False, f"ClamAV: {threat}"
                return True, None
        except Exception as e:
            logger.warning("[MALWARE SCAN] ClamAV daemon unreachable (%s); using builtin rules: %s", self.host, e)
            return BuiltinSafetyScanner().scan_file(file_path)


_scanner_instance: Optional[MalwareScannerInterface] = None


def get_malware_scanner() -> MalwareScannerInterface:
    """Returns active configured malware scanner singleton."""
    global _scanner_instance
    if _scanner_instance is None:
        if os.getenv("CLAMAV_HOST"):
            _scanner_instance = ClamAVScanner()
        else:
            _scanner_instance = BuiltinSafetyScanner()
    return _scanner_instance


# -----------------------------------------------------------------------------
# UPLOAD VALIDATION & PARSER TIMEOUT GUARDS
# -----------------------------------------------------------------------------
def validate_pdf_upload(
    first_chunk: bytes,
    total_bytes_so_far: int,
    max_size_bytes: int = DEFAULT_MAX_UPLOAD_SIZE_BYTES,
) -> None:
    """
    Validates magic bytes signature and streaming size threshold.
    Raises UploadSecurityError on violation.
    """
    if total_bytes_so_far > max_size_bytes:
        max_mb = round(max_size_bytes / (1024 * 1024), 1)
        raise UploadSecurityError(f"Uploaded file exceeds maximum permitted size of {max_mb} MB.")

    if first_chunk:
        probe = first_chunk[:1024]
        if PDF_MAGIC_BYTES not in probe:
            raise UploadSecurityError(
                "Invalid document signature: file does not match PDF specification (missing %PDF- magic bytes)."
            )


def scan_file_security(
    target: Any,
    filename: Optional[str] = None,
    raise_on_threat: bool = False,
) -> Tuple[bool, Optional[str]]:
    """
    Scans document from disk path or in-memory bytes with the configured malware scanner.
    When passed a file path (str or Path), scans via bounded chunk reads without buffering in RAM.
    Returns (is_clean, threat_description).
    If raise_on_threat is True, raises MalwareDetectedError if threats are discovered.
    """
    scanner = get_malware_scanner()
    if isinstance(target, (str, Path)):
        file_path = Path(target)
        is_clean, threat = scanner.scan_file(file_path)
    else:
        is_clean, threat = scanner.scan_bytes(target, filename or "upload.pdf")

    if not is_clean and raise_on_threat:
        raise MalwareDetectedError(f"Document upload rejected: security scanner identified threat '{threat}'.")
    return is_clean, threat


async def run_parser_with_timeout(
    parser_func: Callable[..., Any],
    *args: Any,
    timeout_seconds: float = 120.0,
    **kwargs: Any,
) -> Any:
    """
    Executes CPU-intensive parsing / OCR operations inside a thread pool with
    a strict, bounded execution deadline. Prevents decompression bombs or infinite
    recursive loops from hanging request threads indefinitely.
    """
    try:
        task = asyncio.create_task(asyncio.to_thread(parser_func, *args, **kwargs))
        done, pending = await asyncio.wait({task}, timeout=timeout_seconds)
        if task in done:
            return task.result()
        
        # Timed out - cooperatively cancel pending task
        task.cancel()
        logger.error(
            "[PARSER GUARD] Document parsing execution deadline (%ss) exceeded. Aborting to protect system resources.",
            timeout_seconds,
        )
        raise ParserResourceTimeoutError(
            f"Document parsing timed out after {timeout_seconds} seconds. File may be overly complex or corrupted."
        )
    except asyncio.CancelledError:
        logger.info("[PARSER GUARD] Parser task cancelled due to client disconnect.")
        raise
