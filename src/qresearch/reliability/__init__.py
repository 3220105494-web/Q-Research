"""Q-Research Reliability — fault injection, determinism, and recovery testing."""
from qresearch.reliability.injector import FaultInjector, get_injector
from qresearch.reliability.models import FaultCategory, FaultInjectionResult, FaultScenario
from qresearch.reliability.scenarios import (
    ALL_SCENARIOS,
    get_all_scenarios,
    get_scenarios_by_category,
)
from qresearch.reliability.assertions import run_assertions
from qresearch.reliability.reports import generate_report

__all__ = [
    "FaultInjector", "get_injector",
    "FaultCategory", "FaultInjectionResult", "FaultScenario",
    "ALL_SCENARIOS", "get_all_scenarios", "get_scenarios_by_category",
    "run_assertions", "generate_report",
]
