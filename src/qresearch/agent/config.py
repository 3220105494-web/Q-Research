"""Agent configuration defaults."""
from pydantic import BaseModel


class AgentConfig(BaseModel):
    max_candidates: int = 5
    max_trials: int = 30
    max_iterations: int = 3
    max_llm_calls: int = 20
    max_tool_calls: int = 100
    max_retries_per_node: int = 2
    require_human_plan_approval: bool = True
    require_human_test_approval: bool = True

    provider: str = "fake"
    model: str = "deepseek-chat"
    base_url: str = ""
    timeout_seconds: int = 60
    temperature: float = 0.1
    max_output_tokens: int = 4096

    graph_version: str = "1.0"
    prompt_registry_version: str = "1.0"
