"""FastAPI application factory."""
from __future__ import annotations

import os
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from qresearch.api.errors import QResearchAPIError, generic_exception_handler, qresearch_error_handler
from qresearch.api.health import router as health_router
from qresearch.api.agents import router as agents_router
from qresearch.api.approvals import router as approvals_router
from qresearch.api.experiments import router as experiments_router
from qresearch.api.critics import router as critics_router
from qresearch.api.reports import router as reports_router
from qresearch.api.artifacts import router as artifacts_router


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns:
        Configured FastAPI app with all routes and middleware.
    """
    app = FastAPI(
        title="Q-Research API",
        description="Auditable Agentic Quantitative Research Platform",
        version="1.0.0",
        docs_url="/docs",
        redoc_url=None,
    )

    # CORS — localhost only by default
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:8501", "http://localhost:8501"],
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    # Request ID middleware
    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        request.state.request_id = uuid.uuid4().hex[:12]
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    # Body size limit (10MB)
    @app.middleware("http")
    async def limit_body_size(request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > 10 * 1024 * 1024:
            from fastapi.responses import JSONResponse
            return JSONResponse(
                status_code=413,
                content={"error_code": "PAYLOAD_TOO_LARGE", "message": "Request body exceeds 10MB limit."},
            )
        return await call_next(request)

    # Security headers
    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["Content-Security-Policy"] = "default-src 'self'"
        return response

    # Optional API token authentication (demo mode can skip)
    @app.middleware("http")
    async def optional_auth(request: Request, call_next):
        token = os.environ.get("QRESEARCH_API_TOKEN", "")
        if token and request.url.path not in ("/health", "/version", "/docs", "/openapi.json"):
            import secrets
            auth = request.headers.get("Authorization", "")
            if not auth.startswith("Bearer ") or not secrets.compare_digest(auth[7:], token):
                from fastapi.responses import JSONResponse
                return JSONResponse(
                    status_code=401,
                    content={"error_code": "UNAUTHORIZED", "message": "Valid API token required."},
                )
        return await call_next(request)

    # Error handlers
    app.add_exception_handler(QResearchAPIError, qresearch_error_handler)
    app.add_exception_handler(Exception, generic_exception_handler)

    # Register routers
    app.include_router(health_router)
    app.include_router(agents_router)
    app.include_router(approvals_router)
    app.include_router(experiments_router)
    app.include_router(critics_router)
    app.include_router(reports_router)
    app.include_router(artifacts_router)

    return app
