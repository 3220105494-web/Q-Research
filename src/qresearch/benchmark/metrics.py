"""Agent governance metrics — efficiency, correctness, and safety indicators."""
from __future__ import annotations

from typing import Any


def compute_governance_metrics(results: dict[str, Any]) -> dict[str, Any]:
    """Compute governance metrics from benchmark results.

    When candidate_count is 0, leakage and dedup rates are null (no sample to compute from).
    null is displayed as 'N/A' in reports, not 0.
    """
    total_candidates = results.get("total_candidates", 0)

    def _leakage_ratio(rejected: int, total: int) -> float | None:
        if total == 0:
            return None  # N/A — no sample
        return round(rejected / total, 4)

    return {
        "leakage_candidate_count": total_candidates,
        "leakage_candidate_rejected_count": results.get("leakage_rejected", 0),
        "leakage_rejection_rate": _leakage_ratio(
            results.get("leakage_rejected", 0), total_candidates,
        ),
        "valid_candidate_rate": _safe_ratio(
            results.get("valid_candidates", 0),
            max(total_candidates, 1),
        ),
        "exact_duplicate_rejection_rate": _leakage_ratio(
            results.get("exact_dupes_rejected", 0), total_candidates,
        ),
        "numeric_duplicate_detection_rate": _safe_ratio(
            results.get("numeric_dupes_detected", 0),
            max(results.get("similar_pairs", 0), 1) if results.get("similar_pairs", 0) > 0 else 0,
        ),
        "numeric_duplicate_detection_rate": _safe_ratio(
            results.get("numeric_dupes_detected", 0),
            results.get("similar_pairs", 1),
        ),
        "trial_cache_hit_rate": _safe_ratio(
            results.get("cache_hits", 0),
            results.get("total_trials", 1),
        ),
        "trials_avoided_by_dedup": results.get("trials_avoided_by_dedup", 0),
        "known_failure_recurrence_rate": _safe_ratio(
            results.get("failure_recurrences", 0),
            results.get("total_failures", 1),
        ),
        "test_access_violations_blocked": results.get("test_access_blocked", 0),
        "report_reproducibility_rate": _safe_ratio(
            results.get("reproducible_reports", 0),
            results.get("total_reports", 1),
        ),
        "checkpoint_recovery_success_rate": _safe_ratio(
            results.get("successful_recoveries", 0),
            results.get("recovery_attempts", 1),
        ),
        "critic_decision_consistency": _safe_ratio(
            results.get("consistent_decisions", 0),
            results.get("total_decisions", 1),
        ),
        "llm_calls_per_accepted_candidate": _safe_ratio(
            results.get("llm_calls", 0),
            results.get("accepted_candidates", 1),
        ),
        "tool_calls_per_completed_experiment": _safe_ratio(
            results.get("tool_calls", 0),
            results.get("completed_experiments", 1),
        ),
    }


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return round(numerator / denominator, 4)
