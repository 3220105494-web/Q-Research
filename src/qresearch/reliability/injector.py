"""Fault injector — gated by QRESEARCH_FAULT_INJECTION=true."""
from __future__ import annotations

import os
from typing import Any


class FaultInjector:
    """Inject faults into agent, data, or infrastructure components.

    Only active when QRESEARCH_FAULT_INJECTION=true.
    In production, this is always disabled.
    """

    ENABLED_ENV = "QRESEARCH_FAULT_INJECTION"

    def __init__(self):
        self._enabled = os.environ.get(self.ENABLED_ENV, "").lower() == "true"
        self._active_scenarios: list[str] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    def enable(self) -> None:
        self._enabled = True

    def disable(self) -> None:
        self._enabled = False

    def inject_llm_timeout(self) -> bool:
        if not self._enabled:
            return False
        self._active_scenarios.append("llm_timeout")
        return True

    def inject_llm_invalid_json(self) -> bool:
        if not self._enabled:
            return False
        self._active_scenarios.append("llm_invalid_json")
        return True

    def inject_llm_empty_response(self) -> bool:
        if not self._enabled:
            return False
        self._active_scenarios.append("llm_empty")
        return True

    def inject_process_interrupt(self, at_stage: str) -> bool:
        if not self._enabled:
            return False
        self._active_scenarios.append(f"interrupt_{at_stage}")
        return True

    def inject_artifact_missing(self, artifact_id: str) -> bool:
        if not self._enabled:
            return False
        self._active_scenarios.append(f"artifact_missing_{artifact_id}")
        return True

    def inject_artifact_corrupted(self, artifact_id: str) -> bool:
        if not self._enabled:
            return False
        self._active_scenarios.append(f"artifact_corrupted_{artifact_id}")
        return True

    def inject_db_readonly(self) -> bool:
        if not self._enabled:
            return False
        self._active_scenarios.append("db_readonly")
        return True

    def inject_db_partial_write(self) -> bool:
        if not self._enabled:
            return False
        self._active_scenarios.append("db_partial_write")
        return True

    def get_active_scenarios(self) -> list[str]:
        return list(self._active_scenarios)

    def reset(self) -> None:
        self._active_scenarios.clear()


def get_injector() -> FaultInjector:
    return FaultInjector()
