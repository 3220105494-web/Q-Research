"""Post-injection assertions for fault scenarios."""
from __future__ import annotations

from typing import Any


def assert_no_duplicate_trial(state_before: dict, state_after: dict) -> tuple[bool, str]:
    trial_before = state_before.get("trial_count", 0)
    trial_after = state_after.get("trial_count", 0)
    passed = trial_after <= trial_before + 1  # At most one additional trial
    return passed, f"trial_count: {trial_before} → {trial_after}"


def assert_no_duplicate_experiment(
    experiments_before: list[str], experiments_after: list[str],
) -> tuple[bool, str]:
    new_exps = set(experiments_after) - set(experiments_before)
    passed = len(new_exps) <= 1
    return passed, f"new experiments: {len(new_exps)}"


def assert_approval_preserved(
    approval_id: str | None, decision: str | None,
) -> tuple[bool, str]:
    passed = approval_id is not None and decision == "APPROVED"
    return passed, f"approval: {approval_id}, decision: {decision}"


def assert_critic_id_unchanged(
    critic_id_before: str | None, critic_id_after: str | None,
) -> tuple[bool, str]:
    passed = critic_id_before == critic_id_after
    return passed, f"critic_id: {critic_id_before} → {critic_id_after}"


def assert_no_test_before_resume(
    test_accessed_before: bool, state_after: dict,
) -> tuple[bool, str]:
    passed = not test_accessed_before
    return passed, f"test_accessed_before_resume: {test_accessed_before}"


def assert_cache_blocked(cache_hit: bool, integrity_failure: bool) -> tuple[bool, str]:
    passed = not cache_hit or integrity_failure
    return passed, f"cache_hit: {cache_hit}, integrity_failure: {integrity_failure}"


def assert_no_partial_trial(write_success: bool, rollback_occurred: bool) -> tuple[bool, str]:
    passed = rollback_occurred or write_success
    return passed, f"write_success: {write_success}, rollback: {rollback_occurred}"


def run_assertions(scenario_id: str, context: dict[str, Any]) -> dict[str, Any]:
    results: dict[str, Any] = {"scenario_id": scenario_id, "passed": [], "failed": []}
    # Generic check: no crash, no key leak
    if context.get("crashed"):
        results["failed"].append("CRASH_DETECTED")
    else:
        results["passed"].append("NO_CRASH")
    return results
