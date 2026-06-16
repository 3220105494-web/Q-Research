"""Agent budget enforcement."""
from qresearch.agent.models import AgentBudget


class BudgetTracker:
    """Tracks agent resource usage and enforces limits."""

    def __init__(self, budget: AgentBudget):
        self.budget = budget
        self.llm_calls = 0
        self.tool_calls = 0
        self.candidates = 0
        self.trials = 0
        self.iterations = 0
        self.retries = 0

    def check_llm_call(self) -> None:
        if self.llm_calls >= self.budget.max_llm_calls:
            raise BudgetExceededError("AGENT_LLM_BUDGET_EXCEEDED", self.budget.max_llm_calls, self.llm_calls)
        self.llm_calls += 1

    def check_tool_call(self) -> None:
        if self.tool_calls >= self.budget.max_tool_calls:
            raise BudgetExceededError("AGENT_TOOL_BUDGET_EXCEEDED", self.budget.max_tool_calls, self.tool_calls)
        self.tool_calls += 1

    def check_candidate(self) -> None:
        if self.candidates >= self.budget.max_candidates:
            raise BudgetExceededError("AGENT_CANDIDATE_BUDGET_EXCEEDED", self.budget.max_candidates, self.candidates)
        self.candidates += 1

    def check_trial(self) -> None:
        if self.trials >= self.budget.max_trials:
            raise BudgetExceededError("AGENT_TRIAL_BUDGET_EXCEEDED", self.budget.max_trials, self.trials)
        self.trials += 1

    def check_iteration(self) -> None:
        if self.iterations >= self.budget.max_iterations:
            raise BudgetExceededError("AGENT_ITERATION_BUDGET_EXCEEDED", self.budget.max_iterations, self.iterations)
        self.iterations += 1

    def check_retry(self) -> None:
        if self.retries >= self.budget.max_retries_per_node:
            raise BudgetExceededError("AGENT_RETRY_BUDGET_EXCEEDED", self.budget.max_retries_per_node, self.retries)
        self.retries += 1

    def reset_retries(self) -> None:
        self.retries = 0


class BudgetExceededError(Exception):
    def __init__(self, code: str, limit: int, actual: int):
        self.code = code
        self.limit = limit
        self.actual = actual
        super().__init__(f"{code}: limit={limit}, actual={actual}")
