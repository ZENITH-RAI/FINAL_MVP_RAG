"""
End-to-End Verification Test Suite:
1. Static widget.js delivery & Shadow DOM encapsulation
2. Tenant domain whitelisting & CORS middleware
3. Client health check readiness (/health/ready)
4. Admin panel Red Zone real-time SSE streaming & embed code generator
5. Deletion of obsolete web/templates/index.html
"""

import asyncio
import json
import os
from pathlib import Path
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
import httpx

# Setup root path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "online") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "online"))

from online.db.pool import acquire_connection, close_db_pool, init_db_pool
from web.app import app
from web.routers.common import is_origin_whitelisted_for_tenant


async def setup_test_tenants():
    """Seeds test tenants in PostgreSQL for domain whitelisting verification."""
    async with acquire_connection(is_platform_admin=True) as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS tenants (
                tenant_id VARCHAR(64) PRIMARY KEY,
                name VARCHAR(256) NOT NULL,
                tier VARCHAR(64) NOT NULL DEFAULT 'Enterprise',
                custom_knobs JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
        """)
        # Ensure test tenant with allowed domains
        knobs = {
            "allowed_domains": ["whitelisted-client.com", "*.partner-network.org", "https://trusted-portal.io:8443"],
            "company_name": "Test Embed Corp",
            "tier": "Enterprise"
        }
        await conn.execute("""
            INSERT INTO tenants (tenant_id, name, tier, custom_knobs, created_at)
            VALUES ($1, $2, $3, $4::jsonb, NOW())
            ON CONFLICT (tenant_id) DO UPDATE
            SET name = EXCLUDED.name, custom_knobs = EXCLUDED.custom_knobs;
        """, "test_embed_corp", "Test Embed Corp", "Enterprise", json.dumps(knobs))


async def run_tests():
    print("=" * 80)
    print("RUNNING ZENITH RAG FRONTEND & WIDGET VERIFICATION SUITE")
    print("=" * 80)

    await init_db_pool()
    await setup_test_tenants()

    try:
        # -------------------------------------------------------------------------
        # TEST 1: Tenant Domain Verification Helper (is_origin_whitelisted_for_tenant)
        # -------------------------------------------------------------------------
        print("\n[TEST 1] Testing is_origin_whitelisted_for_tenant logic...")
        
        # Localhost / loopback bypass
        assert await is_origin_whitelisted_for_tenant("http://localhost:3000", "test_embed_corp") is True
        assert await is_origin_whitelisted_for_tenant("http://127.0.0.1:8080", "test_embed_corp") is True
        assert await is_origin_whitelisted_for_tenant("localhost:5173", "any_tenant") is True

        # Exact match
        assert await is_origin_whitelisted_for_tenant("https://whitelisted-client.com", "test_embed_corp") is True
        assert await is_origin_whitelisted_for_tenant("http://whitelisted-client.com:8000", "test_embed_corp") is True
        assert await is_origin_whitelisted_for_tenant("whitelisted-client.com", "test_embed_corp") is True

        # Wildcard subdomain (*.partner-network.org)
        assert await is_origin_whitelisted_for_tenant("https://sub.partner-network.org", "test_embed_corp") is True
        assert await is_origin_whitelisted_for_tenant("https://deep.nested.partner-network.org:3000", "test_embed_corp") is True
        assert await is_origin_whitelisted_for_tenant("https://partner-network.org", "test_embed_corp") is True

        # Scheme and port in allowed domain config (https://trusted-portal.io:8443)
        assert await is_origin_whitelisted_for_tenant("https://trusted-portal.io", "test_embed_corp") is True

        # Unauthorized origins
        assert await is_origin_whitelisted_for_tenant("https://unauthorized-attacker.com", "test_embed_corp") is False
        assert await is_origin_whitelisted_for_tenant("https://notwhitelisted-client.com", "test_embed_corp") is False
        assert await is_origin_whitelisted_for_tenant("https://evilpartner-network.org", "test_embed_corp") is False

        print("✓ [TEST 1 PASSED] is_origin_whitelisted_for_tenant correctly handles localhost bypass, exact matches, and wildcard subdomains.")

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            admin_key = os.getenv("RAG_ADMIN_API_KEY", "admin-super-key-99999")
            auth_headers = {"X-API-Key": admin_key}

            # -------------------------------------------------------------------------
            # TEST 2: Static widget.js delivery & Shadow DOM encapsulation
            # -------------------------------------------------------------------------
            print("\n[TEST 2] Testing /static/widget.js delivery...")
            res = await client.get("/static/widget.js")
            assert res.status_code == 200, f"Expected 200, got {res.status_code}"
            assert "javascript" in res.headers.get("content-type", "").lower()
            widget_text = res.text
            assert "attachShadow" in widget_text, "widget.js must use Shadow DOM encapsulation"
            assert "zenith-chat-widget-root" in widget_text, "widget.js must attach to custom root"
            assert "data-tenant" in widget_text, "widget.js must read data-tenant"
            assert "data-title" in widget_text, "widget.js must read data-title"
            assert "data-color" in widget_text, "widget.js must read data-color"
            assert "data-position" in widget_text, "widget.js must read data-position"
            assert "/api/phase10/stream" in widget_text, "widget.js must stream from /api/phase10/stream"
            print("✓ [TEST 2 PASSED] /static/widget.js is reachable and contains complete Shadow DOM implementation.")

            # -------------------------------------------------------------------------
            # TEST 3: Dynamic CORS & Domain Whitelisting Middleware
            # -------------------------------------------------------------------------
            print("\n[TEST 3] Testing dynamic origin CORS middleware...")
            
            # 3a. Unauthorized origin request to /api/phase10/stream should be 403 Forbidden
            unauth_origin = "https://unauthorized-hacker.com"
            res_blocked = await client.post(
                "/api/phase10/stream",
                headers={"Origin": unauth_origin, **auth_headers},
                json={"query": "test query", "tenant_id": "test_embed_corp"}
            )
            assert res_blocked.status_code == 403, f"Expected 403, got {res_blocked.status_code}"
            blocked_json = res_blocked.json()
            expected_msg = f"Forbidden: Domain '{unauth_origin}' is not authorized to embed the assistant for tenant 'test_embed_corp'."
            assert blocked_json.get("detail") == expected_msg, f"Expected '{expected_msg}', got '{blocked_json.get('detail')}'"
            print("✓ [TEST 3a PASSED] Unapproved origin blocked with HTTP 403 and descriptive security message.")

            # 3b. OPTIONS CORS preflight for unauthorized origin should be 403 Forbidden
            res_opt_blocked = await client.options(
                "/api/phase10/stream",
                headers={
                    "Origin": unauth_origin,
                    "Access-Control-Request-Method": "POST",
                    "X-Tenant-ID": "test_embed_corp"
                }
            )
            assert res_opt_blocked.status_code == 403, f"Expected 403 on preflight, got {res_opt_blocked.status_code}"
            print("✓ [TEST 3b PASSED] CORS preflight OPTIONS for unapproved origin blocked with 403.")

            # 3c. OPTIONS CORS preflight for whitelisted origin should be 200 with CORS headers
            whitelisted_origin = "https://whitelisted-client.com"
            res_opt_allowed = await client.options(
                "/api/phase10/stream",
                headers={
                    "Origin": whitelisted_origin,
                    "Access-Control-Request-Method": "POST",
                    "X-Tenant-ID": "test_embed_corp"
                }
            )
            assert res_opt_allowed.status_code == 200, f"Expected 200 on preflight, got {res_opt_allowed.status_code}"
            assert res_opt_allowed.headers.get("access-control-allow-origin") == whitelisted_origin
            assert res_opt_allowed.headers.get("access-control-allow-credentials") == "true"
            print("✓ [TEST 3c PASSED] CORS preflight OPTIONS for whitelisted origin succeeded with matching CORS headers.")

            # 3d. Whitelisted origin to /api/phase10/stream should return 200 / SSE stream with CORS headers
            res_allowed = await client.post(
                "/api/phase10/stream",
                headers={"Origin": whitelisted_origin, **auth_headers},
                json={"query": "test query", "tenant_id": "test_embed_corp"}
            )
            assert res_allowed.status_code == 200, f"Expected 200, got {res_allowed.status_code}"
            assert res_allowed.headers.get("access-control-allow-origin") == whitelisted_origin
            assert res_allowed.headers.get("access-control-allow-credentials") == "true"
            assert "text/event-stream" in res_allowed.headers.get("content-type", "")
            print("✓ [TEST 3d PASSED] Whitelisted origin receives HTTP 200 SSE stream with matching Access-Control-Allow-Origin.")

            # 3e. Localhost origin bypass should return 200 with CORS headers
            res_local = await client.post(
                "/api/phase10/stream",
                headers={"Origin": "http://localhost:3000", **auth_headers},
                json={"query": "test query", "tenant_id": "test_embed_corp"}
            )
            assert res_local.status_code == 200
            assert res_local.headers.get("access-control-allow-origin") == "http://localhost:3000"
            print("✓ [TEST 3e PASSED] Localhost origin bypass operates with valid CORS headers.")

            # -------------------------------------------------------------------------
            # TEST 4: Client Health Probe (/health/ready) & client.html Status
            # -------------------------------------------------------------------------
            print("\n[TEST 4] Testing health check endpoints...")
            res_ready = await client.get("/health/ready")
            assert res_ready.status_code in (200, 503)
            ready_json = res_ready.json()
            assert "status" in ready_json
            assert "database_connected" in ready_json
            assert ready_json["status"] == "ready"
            assert ready_json["database_connected"] is True
            print(f"✓ [TEST 4a PASSED] /health/ready reports status='{ready_json['status']}', database_connected={ready_json['database_connected']}.")

            # Verify client.html content has the bug fix
            client_html = (PROJECT_ROOT / "web" / "client.html").read_text(encoding="utf-8")
            assert "/health/ready" in client_html, "client.html must fetch /health/ready instead of /api/health"
            assert "data.status === 'ready' && data.database_connected" in client_html, "client.html must check data.status === 'ready'"
            print("✓ [TEST 4b PASSED] client.html checkHealth() verifies readiness and database connection correctly.")

            # -------------------------------------------------------------------------
            # TEST 5: Admin Panel & Templates Verification
            # -------------------------------------------------------------------------
            print("\n[TEST 5] Testing Admin Panel enhancements & dead template deletion...")
            admin_html = (PROJECT_ROOT / "web" / "admin.html").read_text(encoding="utf-8")
            
            # Verify fake typewriter is gone and real SSE stream is used
            assert "fetch('/api/phase10/stream'" in admin_html, "handleRedQuery must use /api/phase10/stream"
            assert "res.body.getReader()" in admin_html, "handleRedQuery must use ReadableStream getReader"
            assert "TextDecoder" in admin_html, "handleRedQuery must decode chunks using TextDecoder"
            assert "typeTick()" not in admin_html, "Fake typewriter slicing loop (typeTick) must be removed"
            print("✓ [TEST 5a PASSED] admin.html Red Zone sandbox uses real-time SSE streaming.")

            # Verify Allowed Domains in Blue and Green zones
            assert "blue-allowed-domains" in admin_html
            assert "green-allowed-domains" in admin_html
            assert "saveGreenTenantDomains" in admin_html
            assert "/static/widget.js" in admin_html
            assert "data-tenant=" in admin_html
            print("✓ [TEST 5b PASSED] admin.html contains Allowed Domains fields and Embed Widget card.")

            # Verify dead template index.html is deleted
            template_file = PROJECT_ROOT / "web" / "templates" / "index.html"
            assert not template_file.exists(), "web/templates/index.html must be removed"
            print("✓ [TEST 5c PASSED] Dead template web/templates/index.html is deleted.")

        print("\n" + "=" * 80)
        print("ALL 5 VERIFICATION CHECKS PASSED WITH 100% SUCCESS!")
        print("=" * 80)
    finally:
        await close_db_pool()


if __name__ == "__main__":
    asyncio.run(run_tests())
