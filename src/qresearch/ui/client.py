"""UI client — calls FastAPI endpoints, never direct DB/FS access."""
from __future__ import annotations

import os
from typing import Any

import httpx


def get_api_base() -> str:
    """Get the API base URL."""
    return os.environ.get("QRESEARCH_API_URL", "http://127.0.0.1:8000")


def get_health() -> dict[str, Any]:
    """GET /health"""
    try:
        resp = httpx.get(f"{get_api_base()}/health", timeout=5)
        return resp.json()
    except Exception:
        return {"status": "api_unavailable"}


def create_agent(objective: str, provider: str = "fake", **kwargs) -> dict[str, Any]:
    """POST /agents"""
    payload = {"objective": objective, "provider": provider, **kwargs}
    try:
        resp = httpx.post(f"{get_api_base()}/agents", json=payload, timeout=30)
        return resp.json()
    except Exception:
        return {"error": "API unavailable — running in standalone mode"}


def get_agent(agent_run_id: str) -> dict[str, Any]:
    """GET /agents/{id}"""
    try:
        resp = httpx.get(f"{get_api_base()}/agents/{agent_run_id}", timeout=5)
        return resp.json()
    except Exception:
        return {"error": "API unavailable"}
