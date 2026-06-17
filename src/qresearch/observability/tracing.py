"""OpenTelemetry tracing — spans for agent, tool, and experiment operations."""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any

from qresearch.observability.config import is_enabled, get_service_name
from qresearch.observability.context import get_trace_context
from qresearch.observability.redaction import redact_dict


@contextmanager
def trace_span(name: str, attributes: dict[str, Any] | None = None):
    """Create a trace span. No-op when observability is disabled."""
    start = time.monotonic()
    ctx = get_trace_context()
    attrs = redact_dict({**(attributes or {}), **ctx})
    try:
        yield
    finally:
        duration_ms = (time.monotonic() - start) * 1000
        if is_enabled():
            _emit_span(name, attrs, duration_ms, "success")


@contextmanager
def trace_agent_run(agent_run_id: str):
    with trace_span("agent.run", {"agent_run_id": agent_run_id}):
        yield


@contextmanager
def trace_agent_node(node_name: str):
    with trace_span(f"agent.node.{node_name}", {}):
        yield


@contextmanager
def trace_llm_request(provider: str, model: str):
    with trace_span("llm.request", {"provider": provider, "model": model}):
        yield


@contextmanager
def trace_tool_call(tool_name: str):
    with trace_span("tool.call", {"tool_name": tool_name}):
        yield


@contextmanager
def trace_experiment_run(experiment_id: str):
    with trace_span("experiment.run", {"experiment_id": experiment_id}):
        yield


@contextmanager
def trace_trial_run(trial_id: str):
    with trace_span("trial.run", {"trial_id": trial_id}):
        yield


@contextmanager
def trace_critic_run(critic_id: str):
    with trace_span("critic.run", {"critic_id": critic_id}):
        yield


def _emit_span(name: str, attributes: dict, duration_ms: float, status: str) -> None:
    """Emit span to configured exporter (console for demo)."""
    import json
    span_data = {
        "name": name,
        "service": get_service_name(),
        "attributes": attributes,
        "duration_ms": round(duration_ms, 2),
        "status": status,
    }
    # Console exporter for demo; replace with OTLP in production
    print(f"[TRACE] {json.dumps(span_data, default=str)}")
