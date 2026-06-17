"""Observability configuration — disabled by default."""
from __future__ import annotations

import os


def is_enabled() -> bool:
    return os.environ.get("QRESEARCH_OBSERVABILITY_ENABLED", "false").lower() == "true"


def get_service_name() -> str:
    return os.environ.get("QRESEARCH_SERVICE_NAME", "qresearch")


def get_environment() -> str:
    return os.environ.get("QRESEARCH_ENVIRONMENT", "demo")
