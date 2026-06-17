"""Shared context propagation for traces and logs."""
from __future__ import annotations

import uuid
from contextvars import ContextVar
from typing import Any

agent_run_id_var: ContextVar[str] = ContextVar("agent_run_id", default="")
experiment_id_var: ContextVar[str] = ContextVar("experiment_id", default="")
trial_id_var: ContextVar[str] = ContextVar("trial_id", default="")
tool_call_id_var: ContextVar[str] = ContextVar("tool_call_id", default="")
critic_id_var: ContextVar[str] = ContextVar("critic_id", default="")


def get_trace_context() -> dict[str, Any]:
    return {
        "agent_run_id": agent_run_id_var.get(),
        "experiment_id": experiment_id_var.get(),
        "trial_id": trial_id_var.get(),
        "tool_call_id": tool_call_id_var.get(),
        "critic_id": critic_id_var.get(),
    }


def generate_request_id() -> str:
    return uuid.uuid4().hex[:12]
