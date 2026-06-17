"""Structured logging with mandatory fields and redaction."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from typing import Any

import structlog

from qresearch.observability.context import generate_request_id, get_trace_context
from qresearch.observability.redaction import redact_dict

# Base structlog configuration
structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)

logger = structlog.get_logger()


def log_event(event: str, level: str = "INFO", **extra: Any) -> None:
    """Emit a structured log event with mandatory context fields."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level,
        "event": event,
        "request_id": generate_request_id(),
        **get_trace_context(),
        **extra,
    }
    entry = redact_dict(entry)
    print(json.dumps(entry, default=str), file=sys.stderr, flush=True)


def log_agent_stage_change(agent_run_id: str, from_stage: str, to_stage: str) -> None:
    log_event("agent_stage_change", agent_run_id=agent_run_id,
              from_stage=from_stage, to_stage=to_stage)


def log_tool_call(tool_name: str, status: str, duration_ms: float) -> None:
    log_event("tool_call", tool_name=tool_name, status=status, duration_ms=duration_ms)


def log_approval_wait(approval_id: str, approval_type: str) -> None:
    log_event("approval_wait", approval_id=approval_id, approval_type=approval_type)


def log_test_access_blocked(reason: str) -> None:
    log_event("test_access_blocked", reason=reason, level="WARNING")
