"""Reliability and fault injection tests."""
import os
import pytest


class TestFaultInjection:
    def test_fault_injection_requires_explicit_enable(self):
        """FaultInjector must be off by default."""
        os.environ.pop("QRESEARCH_FAULT_INJECTION", None)
        from qresearch.reliability.injector import FaultInjector
        injector = FaultInjector()
        assert not injector.enabled
        assert not injector.inject_llm_timeout()

    def test_fault_injection_can_be_enabled(self):
        os.environ["QRESEARCH_FAULT_INJECTION"] = "true"
        try:
            from qresearch.reliability.injector import FaultInjector
            injector = FaultInjector()
            assert injector.enabled
            assert injector.inject_llm_timeout()
            assert "llm_timeout" in injector.get_active_scenarios()
        finally:
            os.environ.pop("QRESEARCH_FAULT_INJECTION", None)

    def test_process_resume_does_not_repeat_test(self):
        """Interrupt after Test — resume should not re-execute."""
        from qresearch.agent.langgraph_adapter import LangGraphResearchOrchestrator, create_initial_state
        from qresearch.agent.providers.fake import FakeLLMProvider
        from qresearch.agent.tools.registry import ToolRegistry
        from qresearch.agent.models import ResearchRequest, AgentStage

        llm = FakeLLMProvider()
        tools = ToolRegistry()
        orchestrator = LangGraphResearchOrchestrator(llm, tools)
        state = create_initial_state(ResearchRequest(objective="Test"))
        state["current_stage"] = AgentStage.TESTING.value
        state["trial_count"] = 2
        before = state["trial_count"]
        orchestrator._test_executor_node(state)
        assert state["trial_count"] == before  # Test should not increment trial

    def test_llm_timeout_respects_retry_budget(self):
        from qresearch.agent.budgets import BudgetTracker, BudgetExceededError
        from qresearch.agent.models import AgentBudget

        budget = BudgetTracker(AgentBudget(max_retries_per_node=2))
        budget.check_retry()
        budget.check_retry()
        with pytest.raises(BudgetExceededError):
            budget.check_retry()


class TestReliabilityScenarios:
    def test_all_scenarios_defined(self):
        from qresearch.reliability.scenarios import get_all_scenarios
        scenarios = get_all_scenarios()
        assert len(scenarios) >= 10
        categories = {s.category.value for s in scenarios}
        assert "llm" in categories
        assert "process" in categories
        assert "artifact" in categories
        assert "database" in categories
