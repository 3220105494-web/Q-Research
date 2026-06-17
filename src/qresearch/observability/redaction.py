"""Unified redactor — strips secrets and sensitive data from telemetry."""
from __future__ import annotations

import os
import re
from typing import Any

SENSITIVE_ENV_KEYS = {
    "DEEPSEEK_API_KEY", "API_KEY", "QRESEARCH_API_TOKEN",
    "AUTHORIZATION", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
}

SENSITIVE_HEADERS = {"authorization", "x-api-key", "cookie", "set-cookie"}

PATH_PATTERN = re.compile(r"[A-Za-z]:[\\/]Users[\\/][^\\/]+")  # Windows
PATH_PATTERN_UNIX = re.compile(r"/home/[^/]+")  # Linux


def redact_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Remove sensitive keys from a dict. Returns a new dict."""
    result = {}
    for key, value in data.items():
        if key.upper() in SENSITIVE_ENV_KEYS or key.lower() in SENSITIVE_HEADERS:
            result[key] = "[REDACTED]"
        elif isinstance(value, dict):
            result[key] = redact_dict(value)
        elif isinstance(value, list):
            result[key] = [redact_dict(v) if isinstance(v, dict) else v for v in value]
        elif isinstance(value, str):
            result[key] = _redact_path(value)
        else:
            result[key] = value
    return result


def _redact_path(text: str) -> str:
    text = PATH_PATTERN.sub("[USER_HOME]", text)
    text = PATH_PATTERN_UNIX.sub("[USER_HOME]", text)
    return text


def is_api_key_present(text: str) -> bool:
    """Check if a string contains patterns matching API keys."""
    patterns = [
        r"sk-ant-[a-zA-Z0-9_-]+",
        r"sk-[a-zA-Z0-9]{20,}",
        r"ghp_[a-zA-Z0-9]{20,}",
    ]
    for pat in patterns:
        if re.search(pat, text):
            return True
    return False
