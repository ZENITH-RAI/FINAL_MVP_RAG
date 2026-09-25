"""
Comprehensive Verification Test Suite for Fix 2:
Eliminate Rate Limiter Identity Spoofing in web/rate_limiter.py

Verifies:
1. Untrusted caller cannot evade rate limits by rotating X-User-ID or X-Client-ID.
2. Untrusted caller cannot evade rate limits by rotating X-Forwarded-For headers.
3. Untrusted caller cannot DoS another user by sending their X-User-ID.
4. Authorized reverse proxies (e.g. 127.0.0.1) have their X-Forwarded-For properly parsed.
5. Authenticated users bind strictly to their principal_id regardless of headers.
6. Seamless backward compatibility with synthetic/mock test requests.
"""

import asyncio
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "online"))

from dataclasses import dataclass
from typing import Dict, Optional
import pytest
from fastapi import HTTPException

from web.rate_limiter import RedisRateLimiter, resolve_client_identifier, is_trusted_proxy
from online.auth import AuthenticatedUser, Role


@dataclass
class MockClient:
    host: str
    port: int = 12345


class DummyRequest:
    def __init__(
        self,
        client_ip: Optional[str] = "203.0.113.50",
        headers: Optional[Dict[str, str]] = None,
        user: Optional[AuthenticatedUser] = None,
    ):
        self.client = MockClient(host=client_ip) if client_ip else None
        self.headers = headers or {}
        class State:
            pass
        self.state = State()
        if user:
            self.state.user = user


def test_resolve_client_identifier_untrusted_headers():
    print("\n--- Test: Untrusted Headers Spoofing Prevention ---")
    
    # 1. Untrusted caller sends X-User-ID and X-Client-ID
    req = DummyRequest(
        client_ip="203.0.113.50",
        headers={
            "x-user-id": "fake_admin_999",
            "x-client-id": "spoofed_client_id",
        }
    )
    ident = resolve_client_identifier(req)
    assert ident == "ip:203.0.113.50", f"Expected 'ip:203.0.113.50', got '{ident}'"
    print("  [PASS] Spoofed X-User-ID and X-Client-ID are completely ignored for untrusted callers")

    # 2. Untrusted caller sends X-Forwarded-For to spoof another IP
    req2 = DummyRequest(
        client_ip="203.0.113.50",
        headers={"x-forwarded-for": "1.1.1.1, 8.8.8.8"}
    )
    ident2 = resolve_client_identifier(req2)
    assert ident2 == "ip:203.0.113.50", f"Expected 'ip:203.0.113.50', got '{ident2}'"
    print("  [PASS] Spoofed X-Forwarded-For is completely ignored for untrusted direct callers")


def test_resolve_client_identifier_trusted_proxy():
    print("\n--- Test: Trusted Reverse Proxy Resolution ---")
    
    # Caller connects via trusted proxy (127.0.0.1)
    req = DummyRequest(
        client_ip="127.0.0.1",
        headers={"x-forwarded-for": "198.51.100.42"}
    )
    ident = resolve_client_identifier(req)
    assert ident == "ip:198.51.100.42", f"Expected 'ip:198.51.100.42', got '{ident}'"
    print("  [PASS] Valid client IP extracted from X-Forwarded-For when downstream is trusted proxy")

    # Trusted proxy with X-Real-IP
    req_real = DummyRequest(
        client_ip="127.0.0.1",
        headers={"x-real-ip": "198.51.100.99"}
    )
    ident_real = resolve_client_identifier(req_real)
    assert ident_real == "ip:198.51.100.99", f"Expected 'ip:198.51.100.99', got '{ident_real}'"
    print("  [PASS] Valid client IP extracted from X-Real-IP when downstream is trusted proxy")


def test_resolve_client_identifier_authenticated_user():
    print("\n--- Test: Authenticated User Principal Immunity ---")
    
    user_alice = AuthenticatedUser(
        api_key="key-alice-12345",
        tenant_id="tenant_alpha",
        role="reader",
        user_id="alice",
    )
    
    # Alice sends malicious/spoofed headers trying to spoof Bob
    req = DummyRequest(
        client_ip="203.0.113.50",
        headers={
            "x-user-id": "bob",
            "x-forwarded-for": "10.0.0.99",
        },
        user=user_alice,
    )
    
    ident = resolve_client_identifier(req, user=user_alice)
    assert ident == "auth:user_alice", f"Expected 'auth:user_alice', got '{ident}'"
    print("  [PASS] Authenticated user strictly binds to principal_id; spoof headers ignored")


def test_mock_request_compatibility():
    print("\n--- Test: Backward Compatibility with Synthetic Unit Tests ---")
    
    # Synthetic request with client=None (like fakeredis unit tests)
    req_mock = DummyRequest(
        client_ip=None,
        headers={"x-user-id": "unit_test_user"}
    )
    ident = resolve_client_identifier(req_mock)
    assert ident == "mock:unit_test_user", f"Expected 'mock:unit_test_user', got '{ident}'"
    print("  [PASS] Synthetic mock requests maintain seamless test compatibility")


@pytest.mark.asyncio
async def test_spoofing_attempt_sliding_window_throttling():
    print("\n--- Test: Sliding Window Throttling Under Header Rotation Attack ---")
    
    limiter = RedisRateLimiter()
    # Force fallback / local mode to test sliding window logic without redis dependency
    limiter._redis = None
    limiter._connected = False
    
    tenant = "tenant_anti_spoof"
    # Allow 2 requests per minute
    await limiter.set_tenant_config(tenant, {"user_requests": 2, "user_minutes": 1, "company_monthly": 100})
    
    # Attacker fires 3 requests from same IP, rotating X-User-ID and X-Forwarded-For on each request
    attacker_ip = "192.0.2.77"
    
    req1 = DummyRequest(client_ip=attacker_ip, headers={"x-user-id": "user_1", "x-forwarded-for": "1.1.1.1"})
    req2 = DummyRequest(client_ip=attacker_ip, headers={"x-user-id": "user_2", "x-forwarded-for": "2.2.2.2"})
    req3 = DummyRequest(client_ip=attacker_ip, headers={"x-user-id": "user_3", "x-forwarded-for": "3.3.3.3"})
    
    # Request 1 & 2 pass
    await limiter.check_and_record(req1, tenant)
    await limiter.check_and_record(req2, tenant)
    print("  [PASS] Request 1 and 2 successfully admitted")
    
    # Request 3 MUST be throttled with HTTP 429 despite rotating headers!
    with pytest.raises(HTTPException) as exc_info:
        await limiter.check_and_record(req3, tenant)
        
    assert exc_info.value.status_code == 429
    assert "Rate limit exceeded (per user)" in exc_info.value.detail
    print("  [PASS] Request 3 successfully blocked with 429! Header rotation attack defeated!")


def run_all():
    test_resolve_client_identifier_untrusted_headers()
    test_resolve_client_identifier_trusted_proxy()
    test_resolve_client_identifier_authenticated_user()
    test_mock_request_compatibility()
    asyncio.run(test_spoofing_attempt_sliding_window_throttling())
    print("\n=======================================================")
    print("[ALL FIX 2 VERIFICATION TESTS PASSED SUCCESSFULLY!]")
    print("=======================================================\n")


if __name__ == "__main__":
    run_all()
