"""
Enterprise Security Headers & Content Security Policy (CSP) Middleware for ZenithRAI.

Protects against:
1. Clickjacking (X-Frame-Options: SAMEORIGIN / frame-ancestors: 'self')
2. MIME-sniffing (X-Content-Type-Options: nosniff)
3. Cross-Site Scripting (Content-Security-Policy with strict directives)
4. Referrer credential leakage (Referrer-Policy: strict-origin-when-cross-origin)
5. Sensitive hardware/API access (Permissions-Policy)
6. Authenticated response caching in intermediate proxies (Cache-Control: no-store, private)
7. Transport downgrade attacks (Strict-Transport-Security)
"""

import os
from typing import Callable, Optional
from fastapi import FastAPI, Request, Response
from starlette.middleware.base import BaseHTTPMiddleware


def get_content_security_policy() -> str:
    """
    Constructs a hardened, application-compatible Content Security Policy.
    Permits necessary CDNs for TailwindCSS, Lucide, Google Fonts, and Google Material Symbols
    while strictly disallowing unsafe object embedding and restricting connections.
    """
    # Allow overriding or extending connect-src via environment (e.g. for external microservices)
    extra_connect = os.getenv("RAG_CSP_CONNECT_SRC", "").strip()
    connect_src = "'self' ws: wss:"
    if extra_connect:
        connect_src += f" {extra_connect}"

    policy_directives = [
        "default-src 'self'",
        "script-src 'self' 'unsafe-inline' https://cdn.tailwindcss.com https://unpkg.com",
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
        "font-src 'self' https://fonts.gstatic.com data:",
        "img-src 'self' data: blob: https:",
        f"connect-src {connect_src}",
        "frame-ancestors 'self'",
        "base-uri 'self'",
        "form-action 'self'",
        "object-src 'none'",
    ]
    return "; ".join(policy_directives)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """
    FastAPI / Starlette middleware enforcing enterprise-grade HTTP security headers
    and strict caching policies across all endpoints.
    """

    def __init__(self, app: FastAPI, csp_header: Optional[str] = None):
        super().__init__(app)
        self.csp_header = csp_header or get_content_security_policy()

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        response: Response = await call_next(request)

        # 1. Content Security Policy
        response.headers["Content-Security-Policy"] = self.csp_header

        # 2. Clickjacking Protection
        response.headers["X-Frame-Options"] = "SAMEORIGIN"

        # 3. MIME-Sniffing Prevention
        response.headers["X-Content-Type-Options"] = "nosniff"

        # 4. Referrer Policy
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"

        # 5. Permissions Policy (Restrict camera, microphone, geolocation, payment APIs)
        response.headers["Permissions-Policy"] = (
            "accelerometer=(), camera=(), geolocation=(), gyroscope=(), "
            "magnetometer=(), microphone=(), payment=(), usb=()"
        )

        # 6. Cache Control for Authenticated & Dynamic API/HTML Responses
        path = request.url.path
        is_static = any(path.endswith(ext) for ext in (".css", ".js", ".png", ".jpg", ".jpeg", ".svg", ".ico", ".woff", ".woff2"))
        
        if not is_static:
            # Prevent caching of sensitive tenant data, chat history, or API outputs
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"

        # 7. Strict-Transport-Security (HSTS) in production or over HTTPS
        is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
        is_prod = os.getenv("ENVIRONMENT", "development").strip().lower() in ("prod", "production")
        if is_https or is_prod:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains; preload"

        return response


def configure_security_headers(app: FastAPI, csp_header: Optional[str] = None) -> None:
    """Applies SecurityHeadersMiddleware to a FastAPI application."""
    app.add_middleware(SecurityHeadersMiddleware, csp_header=csp_header)
