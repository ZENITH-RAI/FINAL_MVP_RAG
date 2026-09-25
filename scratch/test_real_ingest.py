"""
Test real PDF ingestion through /api/ingest/stream.
"""

import asyncio
import os
from pathlib import Path
import sys

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "online"))

from online.db.pool import close_db_pool, init_db_pool
from web.app import app


async def test_ingest():
    await init_db_pool()
    pdf_path = PROJECT_ROOT / "scratch" / "zenith_cloud_architecture.pdf"
    assert pdf_path.exists(), f"Missing {pdf_path}"

    admin_key = os.getenv("RAG_ADMIN_API_KEY", "admin-super-key-99999")
    headers = {"X-API-Key": admin_key}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=120.0) as client:
        with open(pdf_path, "rb") as f:
            files = {"file": ("zenith_cloud_architecture.pdf", f, "application/pdf")}
            data = {
                "tenant_id": "nepal_ai_corp",
                "fast_ingest": "true",
                "skip_normalization": "true",
                "overwrite": "true"
            }
            res = await client.post(
                "/api/ingest/stream",
                headers=headers,
                data=data,
                files=files
            )

        print(f"Status Code: {res.status_code}")
        print("Content Type:", res.headers.get("content-type"))
        
        events = res.text.split("\n\n")
        print(f"Total SSE events received: {len(events)}")
        has_error = False
        for ev in events:
            if not ev.strip():
                continue
            for line in ev.split("\n"):
                if line.startswith("event: error"):
                    has_error = True
                    print(f"ERROR EVENT: {ev}")
                elif line.startswith("event: complete"):
                    print("INGESTION COMPLETED SUCCESSFULLY!")

        if not has_error and res.status_code == 200:
            print("\n[SUCCESS] Ingestion pipeline ran through all phases successfully!")
        else:
            print(f"\n[FAILURE] Response body: {res.text[:1000]}")

    await close_db_pool()


if __name__ == "__main__":
    asyncio.run(test_ingest())
