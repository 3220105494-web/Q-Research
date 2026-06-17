"""Fault injection models."""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class FaultCategory(str, Enum):
    LLM = "llm"
    PROCESS = "process"
    ARTIFACT = "artifact"
    DATABASE = "database"
    DISK = "disk"


class FaultScenario(BaseModel):
    scenario_id: str
    category: FaultCategory
    description: str
    inject_at: str  # node name or stage
    expected_recovery: str
    expected_assertions: list[str]


class FaultInjectionResult(BaseModel):
    scenario_id: str
    passed: bool
    actual_recovery: str
    assertions_passed: list[str]
    assertions_failed: list[str]
    error_codes: list[str]
    agent_blocked: bool = False
