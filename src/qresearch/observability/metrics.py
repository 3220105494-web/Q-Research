"""Metrics counters — agent, LLM, tool, trial, critic statistics."""
from __future__ import annotations

from threading import Lock
from typing import Any


class MetricsRegistry:
    """Thread-safe metrics registry. Console exporter for demo."""

    def __init__(self):
        self._lock = Lock()
        self._counters: dict[str, int] = {}
        self._histograms: dict[str, list[float]] = {}

    def increment(self, name: str, value: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + value

    def record_duration(self, name: str, seconds: float) -> None:
        with self._lock:
            if name not in self._histograms:
                self._histograms[name] = []
            self._histograms[name].append(seconds)

    def get_counters(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counters)

    def get_histograms(self) -> dict[str, list[float]]:
        with self._lock:
            return {k: list(v) for k, v in self._histograms.items()}

    def snapshot(self) -> dict[str, Any]:
        return {
            "counters": self.get_counters(),
            "histograms": {k: {
                "count": len(v),
                "sum": sum(v),
                "avg": sum(v) / len(v) if v else 0,
            } for k, v in self.get_histograms().items()},
        }


_registry = MetricsRegistry()


def record_agent_run() -> None:
    _registry.increment("agent_runs_total")


def record_agent_duration(seconds: float) -> None:
    _registry.record_duration("agent_run_duration_seconds", seconds)


def record_agent_blocked() -> None:
    _registry.increment("agent_blocked_total")


def record_llm_call() -> None:
    _registry.increment("llm_calls_total")


def record_llm_failure() -> None:
    _registry.increment("llm_failures_total")


def record_llm_latency(seconds: float) -> None:
    _registry.record_duration("llm_latency_seconds", seconds)


def record_tool_call() -> None:
    _registry.increment("tool_calls_total")


def record_tool_failure() -> None:
    _registry.increment("tool_failures_total")


def record_trial() -> None:
    _registry.increment("trials_total")


def record_trial_cache_hit() -> None:
    _registry.increment("trial_cache_hits_total")


def record_critic_decision(decision: str) -> None:
    _registry.increment("critic_decisions_total")
    _registry.increment(f"critic_decision_{decision}")


def record_test_access_blocked() -> None:
    _registry.increment("test_access_blocked_total")


def record_artifact_integrity_failure() -> None:
    _registry.increment("artifact_integrity_failures_total")


def get_metrics() -> MetricsRegistry:
    return _registry
