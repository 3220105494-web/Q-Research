"""Agent-specific exceptions."""


class AgentError(Exception):
    """Base agent error."""
    pass


class AgentBlockedError(AgentError):
    """Agent blocked — cannot proceed."""
    pass


class AgentBudgetExceededError(AgentError):
    """Resource budget exceeded."""
    pass


class ApprovalRequiredError(AgentError):
    """Human approval required before proceeding."""
    pass


class TestAccessBlockedError(AgentError):
    """Test access denied — gates not satisfied."""
    pass


class ToolNotAllowedError(AgentError):
    """Tool call rejected by allowlist."""
    pass


class StageTransitionError(AgentError):
    """Invalid stage transition."""
    pass
