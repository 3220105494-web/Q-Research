"""Unified structured error handling for the API."""
from __future__ import annotations

import uuid
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse


class QResearchAPIError(Exception):
    """Base exception for API errors with structured output."""
    def __init__(self, error_code: str, message: str, status_code: int = 400):
        self.error_code = error_code
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class TestAccessBlockedAPIError(QResearchAPIError):
    """Test access requires frozen selection, critic approval, and human approval."""
    def __init__(self):
        super().__init__(
            "TEST_ACCESS_BLOCKED",
            "Test access requires frozen selection, critic approval and human approval.",
            403,
        )


class NotFoundError(QResearchAPIError):
    """Resource not found."""
    def __init__(self, resource: str, resource_id: str):
        super().__init__("NOT_FOUND", f"{resource} '{resource_id}' not found.", 404)


class ValidationAPIError(QResearchAPIError):
    """Request validation failed."""
    def __init__(self, message: str):
        super().__init__("VALIDATION_ERROR", message, 422)


async def qresearch_error_handler(request: Request, exc: QResearchAPIError) -> JSONResponse:
    """Global error handler — returns structured errors, no tracebacks."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error_code": exc.error_code,
            "message": exc.message,
            "request_id": str(getattr(request.state, "request_id", uuid.uuid4().hex[:12])),
        },
    )


async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all handler — sanitized, no Python traceback exposed."""
    return JSONResponse(
        status_code=500,
        content={
            "error_code": "INTERNAL_ERROR",
            "message": "An internal error occurred. Check server logs for details.",
            "request_id": str(getattr(request.state, "request_id", uuid.uuid4().hex[:12])),
        },
    )
