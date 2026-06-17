"""FastAPI dependency injection."""
from __future__ import annotations

import os
from typing import Any

from qresearch.agent.models import AgentBudget
from qresearch.agent.providers.base import LLMProvider
from qresearch.agent.providers.fake import FakeLLMProvider
from qresearch.agent.tools.registry import ToolRegistry


def get_provider() -> LLMProvider:
    """Get the LLM provider based on configuration.

    Returns FakeLLMProvider by default (Demo Mode).
    DeepSeek mode activated by QRESEARCH_PROVIDER=deepseek env var.
    """
    provider_name = os.environ.get("QRESEARCH_PROVIDER", "fake")
    if provider_name == "deepseek":
        from qresearch.agent.providers.deepseek import DeepSeekProvider
        return DeepSeekProvider()
    return FakeLLMProvider()


def get_tool_registry() -> ToolRegistry:
    """Get the tool registry with allowlisted tools."""
    registry = ToolRegistry()
    return registry


def get_budget() -> AgentBudget:
    """Get agent budget from environment or defaults."""
    return AgentBudget(
        max_llm_calls=int(os.environ.get("QRESEARCH_MAX_LLM_CALLS", "20")),
        max_tool_calls=int(os.environ.get("QRESEARCH_MAX_TOOL_CALLS", "50")),
        max_candidates=int(os.environ.get("QRESEARCH_MAX_CANDIDATES", "5")),
        max_trials=int(os.environ.get("QRESEARCH_MAX_TRIALS", "10")),
        max_iterations=int(os.environ.get("QRESEARCH_MAX_ITERATIONS", "3")),
        max_retries_per_node=int(os.environ.get("QRESEARCH_MAX_RETRIES", "3")),
    )


def get_db_path() -> str:
    """Get DuckDB database path."""
    return os.environ.get("QRESEARCH_DB_PATH", "./data/qresearch.duckdb")


def get_artifact_dir() -> str:
    """Get artifact storage directory."""
    return os.environ.get("QRESEARCH_ARTIFACT_DIR", "./artifacts")


def get_data_dir() -> str:
    """Get data directory."""
    return os.environ.get("QRESEARCH_DATA_DIR", "./data")
