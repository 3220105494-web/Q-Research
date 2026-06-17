"""Health, version, and capabilities endpoints."""
from __future__ import annotations

import os
import platform

from fastapi import APIRouter

from qresearch.api.dependencies import get_db_path, get_provider
from qresearch.api.schemas import CapabilitiesResponse, HealthResponse, VersionResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """System health check. Returns version and status of key subsystems.
    Does NOT return environment variables, API keys, or secrets.
    """
    provider = get_provider()
    provider_name = "deepseek" if hasattr(provider, "base_url") else "fake"

    # Best-effort database readiness
    db_ready = "ready"
    db_path = get_db_path()
    if db_path != ":memory:" and not os.path.exists(db_path):
        db_ready = "not_found"  # Not an error — DB may be created on first use

    return HealthResponse(
        status="ok",
        version="1.0.0",
        database=db_ready,
        artifact_store="ready",
        provider=provider_name,
    )


@router.get("/version", response_model=VersionResponse)
async def version():
    """Return version information."""
    return VersionResponse(
        version="1.0.0",
        python=platform.python_version(),
    )


@router.get("/capabilities", response_model=CapabilitiesResponse)
async def capabilities():
    """Return system capabilities."""
    provider_name = os.environ.get("QRESEARCH_PROVIDER", "fake")
    return CapabilitiesResponse(
        providers=["fake"] + (["deepseek"] if provider_name == "deepseek" else []),
        data_adapters=["synthetic", "local_csv", "local_parquet", "baostock"],
        critics_enabled=True,
        experiments_enabled=True,
        demo_mode=(provider_name == "fake"),
    )
