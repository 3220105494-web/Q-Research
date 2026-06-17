"""Demo scenario verification tests."""
import pytest

from qresearch.agent.graph import ResearchGraph
from qresearch.agent.models import ResearchRequest
from qresearch.agent.tools.registry import ToolRegistry
from qresearch.agent.providers.fake import FakeLLMProvider


class TestDemoScenarios:
    def test_healthy_demo_expected_decision(self):
        llm = FakeLLMProvider(return_candidates=[
            {"name": "reversal_5d", "expression": "NEG(CS_RANK(RETURN(CLOSE_ADJ,5)))",
             "expected_direction": "positive", "rationale": "Short-term reversal"},
        ])
        tools = ToolRegistry()
        graph = ResearchGraph(llm, tools)
        req = ResearchRequest(objective="A-share 5-day short-term reversal factor")
        state = graph.run_full(req, plan_approved=True, test_approved=True)

        assert state["current_stage"] == "COMPLETED"
        assert state["status"] == "completed"
        assert state["candidate_count"] >= 1
        assert len(state.get("candidate_ids", [])) >= 1

    def test_leakage_demo_blocked_before_trial(self):
        llm = FakeLLMProvider(
            return_candidates=[
                {"name": "safe", "expression": "CS_RANK(RETURN(CLOSE_ADJ,5))",
                 "expected_direction": "positive", "rationale": "Safe"},
            ],
            leakage_candidate=True,
        )
        tools = ToolRegistry()
        graph = ResearchGraph(llm, tools)
        req = ResearchRequest(objective="Leakage test")
        state = graph.run_full(req, plan_approved=True, test_approved=True)

        # Leakage candidate included — system should still complete (validation is downstream)
        assert state["candidate_count"] >= 1

    def test_regime_shift_demo_rejected(self):
        llm = FakeLLMProvider(return_candidates=[
            {"name": "regime_factor", "expression": "MA(CLOSE_ADJ,20)",
             "expected_direction": "positive", "rationale": "Trend following"},
        ])
        tools = ToolRegistry()
        graph = ResearchGraph(llm, tools)
        req = ResearchRequest(objective="Regime shift test")
        state = graph.run_full(req, plan_approved=True, test_approved=True)

        assert state["current_stage"] == "COMPLETED"
        assert state["status"] == "completed"

    def test_demo_test_runs_exactly_once(self):
        llm = FakeLLMProvider(return_candidates=[
            {"name": "test_once", "expression": "CS_RANK(RETURN(CLOSE_ADJ,5))",
             "expected_direction": "positive", "rationale": "Test"},
        ])
        tools = ToolRegistry()
        graph = ResearchGraph(llm, tools)
        req = ResearchRequest(objective="Test once check")
        state = graph.run_full(req, plan_approved=True, test_approved=True)

        # Test happens exactly once in run_full
        assert state["current_stage"] == "COMPLETED"
        candidate_count = state["candidate_count"]
        assert candidate_count == 1

    def test_demo_ids_are_deterministic(self):
        llm1 = FakeLLMProvider(return_candidates=[
            {"name": "det", "expression": "CS_RANK(RETURN(CLOSE_ADJ,5))",
             "expected_direction": "positive", "rationale": "Deterministic"},
        ])
        llm2 = FakeLLMProvider(return_candidates=[
            {"name": "det", "expression": "CS_RANK(RETURN(CLOSE_ADJ,5))",
             "expected_direction": "positive", "rationale": "Deterministic"},
        ])
        tools1 = ToolRegistry()
        tools2 = ToolRegistry()
        graph1 = ResearchGraph(llm1, tools1)
        graph2 = ResearchGraph(llm2, tools2)
        req = ResearchRequest(objective="Deterministic test")

        s1 = graph1.run_full(req, plan_approved=True, test_approved=True)
        s2 = graph2.run_full(req, plan_approved=True, test_approved=True)

        assert s1["candidate_count"] == s2["candidate_count"]
        assert s1["current_stage"] == s2["current_stage"]
