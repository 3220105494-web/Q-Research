"""Typed tool registry — allowlisted tools only."""
from typing import Any


class AgentTool:
    """An allowlisted tool that the agent can invoke."""

    def __init__(self, name: str, description: str, func: Any):
        self.name = name
        self.description = description
        self._func = func
        self.call_count = 0

    def invoke(self, input_data: dict[str, Any]) -> dict[str, Any]:
        self.call_count += 1
        return self._func(input_data)


class ToolRegistry:
    """Registry of allowlisted tools the agent can call.
    No shell, sql, file_write, or http_request tools allowed.
    """

    def __init__(self):
        self._tools: dict[str, AgentTool] = {}
        self.call_history: list[dict[str, Any]] = []

    def register(self, tool: AgentTool) -> None:
        self._tools[tool.name] = tool

    def invoke(self, tool_name: str, input_data: dict[str, Any],
               llm_call_count: int = 0, candidate_count: int = 0) -> dict[str, Any]:
        """Invoke a tool by name. Raises KeyError if not allowed."""
        if tool_name not in self._tools:
            raise KeyError(f"Tool '{tool_name}' is not in the allowlist")

        tool = self._tools[tool_name]
        result = tool.invoke(input_data)
        self.call_history.append({
            "tool_name": tool_name,
            "input": input_data,
            "output": result,
        })
        return result

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    def is_allowed(self, tool_name: str) -> bool:
        return tool_name in self._tools
