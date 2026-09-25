"""
Comprehensive Verification Test Suite for Fix 3:
Harden File Ingestion Pipeline (web/app.py)

Verifies:
1. Magic Byte verification rejects spoofed PDFs (b"%PDF-") with HTTP 400.
2. Path traversal attempts (../../evil.pdf) are safely sanitized and confined to tenant directory.
3. File size limit enforcement rejects oversized uploads with HTTP 413 and deletes partial files.
4. Empty file uploads (0 bytes) are rejected with HTTP 400.
5. Non-PDF file extensions (.exe, .py, .sh) are rejected with HTTP 400.
6. RBAC permission check rejects readers (missing 'ingest' permission) with HTTP 403.
7. Tenant filesystem partitioning confines uploads strictly to STORES_DIR/pdf_store/{tenant}/.
"""

import io
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "online"))

# Configure auth environment for test
os.environ["ENVIRONMENT"] = "production"
os.environ["RAG_AUTH_DEV_BYPASS"] = "false"
os.environ["RAG_CORS_ALLOWED_ORIGINS"] = "http://localhost:8000,http://127.0.0.1:8000"
os.environ["RAG_ADMIN_API_KEY"] = "admin-secret-test-key-777"
os.environ["RAG_TENANT_API_KEYS"] = (
    '{"key-uploader-alpha": {"tenant_id": "tenant_alpha", "role": "uploader"}, '
    '"key-reader-alpha": {"tenant_id": "tenant_alpha", "role": "reader"}, '
    '"key-admin-alpha": {"tenant_id": "tenant_alpha", "role": "tenant_admin"}}'
)

from fastapi.testclient import TestClient
import web.app as web_app
from web.app import STORES_DIR, sanitize_filename

client = TestClient(web_app.app)

# Minimal valid PDF header and structure
VALID_PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF"


def run_tests():
    print("\n--- Running Fix 3 Ingestion Security Verification Tests ---")
    passed = 0
    total = 0

    def assert_test(name, condition, details=""):
        nonlocal passed, total
        total += 1
        if condition:
            passed += 1
            print(f"  [PASS] {name}")
        else:
            print(f"  [FAIL] {name}: {details}")

    # 1. Filename Sanitization Unit Tests
    sanitized = sanitize_filename("../../malicious.pdf")
    assert_test(
        "sanitize_filename removes leading directory traversal (../../)",
        sanitized == "malicious.pdf",
        f"got '{sanitized}'"
    )

    sanitized_win = sanitize_filename(r"..\..\..\windows\system32\cmd.pdf")
    assert_test(
        "sanitize_filename removes Windows-style path traversal",
        sanitized_win == "cmd.pdf",
        f"got '{sanitized_win}'"
    )

    sanitized_special = sanitize_filename("test document (v1.0) [confidential].pdf")
    assert_test(
        "sanitize_filename replaces unsafe spaces and symbols",
        sanitized_special == "test_document__v1.0___confidential_.pdf",
        f"got '{sanitized_special}'"
    )

    # 2. Non-PDF Extension Rejection
    res = client.post(
        "/api/ingest/stream",
        headers={"X-API-Key": "key-uploader-alpha"},
        data={"tenant_id": "tenant_alpha"},
        files={"file": ("malware.exe", b"MZ\x90\x00\x03", "application/octet-stream")},
    )
    assert_test(
        "Uploading non-PDF extension (.exe) rejected with 400 Bad Request",
        res.status_code == 400 and "Only PDF" in res.text,
        f"got {res.status_code}: {res.text}"
    )

    # 3. Magic Byte Verification (Spoofed PDF)
    fake_pdf = b"NOT_A_REAL_PDF_THIS_IS_PLAIN_TEXT_PAYLOAD"
    res = client.post(
        "/api/ingest/stream",
        headers={"X-API-Key": "key-uploader-alpha"},
        data={"tenant_id": "tenant_alpha"},
        files={"file": ("spoofed.pdf", fake_pdf, "application/pdf")},
    )
    assert_test(
        "Uploading spoofed PDF (missing %PDF- magic bytes) rejected with 400 Bad Request",
        res.status_code == 400 and "%PDF-" in res.text,
        f"got {res.status_code}: {res.text}"
    )

    # 4. Empty File Rejection (0 bytes)
    res = client.post(
        "/api/ingest/stream",
        headers={"X-API-Key": "key-uploader-alpha"},
        data={"tenant_id": "tenant_alpha"},
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert_test(
        "Uploading empty file (0 bytes) rejected with 400 Bad Request",
        res.status_code == 400 and "empty" in res.text,
        f"got {res.status_code}: {res.text}"
    )

    # 5. RBAC Permission Check (Reader role lacks 'ingest')
    res = client.post(
        "/api/ingest/stream",
        headers={"X-API-Key": "key-reader-alpha"},
        data={"tenant_id": "tenant_alpha"},
        files={"file": ("test.pdf", VALID_PDF_BYTES, "application/pdf")},
    )
    assert_test(
        "Reader role attempting ingestion rejected with 403 Forbidden",
        res.status_code == 403 and "ingest" in res.text,
        f"got {res.status_code}: {res.text}"
    )

    # 6. File Size Limit & Cleanup
    # Temporarily set max bytes to 50 bytes to test payload rejection
    original_max = web_app.MAX_UPLOAD_SIZE_BYTES
    web_app.MAX_UPLOAD_SIZE_BYTES = 50  # tiny limit for test
    oversized_pdf = VALID_PDF_BYTES + (b"A" * 100)
    target_clean = STORES_DIR / "pdf_store" / "tenant_alpha" / "oversized.pdf"
    
    try:
        res = client.post(
            "/api/ingest/stream",
            headers={"X-API-Key": "key-uploader-alpha"},
            data={"tenant_id": "tenant_alpha"},
            files={"file": ("oversized.pdf", oversized_pdf, "application/pdf")},
        )
        assert_test(
            "Oversized upload rejected with 413 Request Entity Too Large",
            res.status_code == 413 and "exceeds maximum" in res.text,
            f"got {res.status_code}: {res.text}"
        )
        assert_test(
            "Partially written oversized file automatically deleted from disk",
            not target_clean.exists(),
            f"file still exists at {target_clean}"
        )
    finally:
        web_app.MAX_UPLOAD_SIZE_BYTES = original_max

    # 7. Path Traversal Upload Defeat & Tenant Partitioning
    res = client.post(
        "/api/ingest/stream",
        headers={"X-API-Key": "key-uploader-alpha"},
        data={"tenant_id": "tenant_alpha"},
        files={"file": ("../../escape_attempt.pdf", VALID_PDF_BYTES, "application/pdf")},
    )
    # The request should succeed the validation phase and stream events
    escaped_file = STORES_DIR / "escape_attempt.pdf"
    partitioned_file = STORES_DIR / "pdf_store" / "tenant_alpha" / "escape_attempt.pdf"
    
    assert_test(
        "Path traversal does NOT write to unpartitioned root store",
        not escaped_file.exists(),
        f"file escaped to {escaped_file}"
    )
    assert_test(
        "File is confined strictly to tenant-partitioned directory",
        partitioned_file.exists(),
        f"file missing from {partitioned_file}"
    )
    
    # Cleanup test artifact
    if partitioned_file.exists():
        partitioned_file.unlink()

    print(f"\nResult: {passed}/{total} tests PASSED.\n")
    if passed == total:
        print("[ALL TESTS PASSED] Fix 3 successfully verified!")
        sys.exit(0)
    else:
        print("[FAILURES DETECTED] Some tests failed.")
        sys.exit(1)


if __name__ == "__main__":
    run_tests()
