"""Overfitting and selection pressure rules."""
from qresearch.critic.models import RuleSeverity
from qresearch.critic.rules.base import BaseRule


class TrialBudgetRespectedRule(BaseRule):
    rule_code = "TRIAL_BUDGET_RESPECTED"
    category = "overfitting"
    severity = RuleSeverity.ERROR

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "trial_budget_respected")
        if ev is None:
            return self._result("NOT_APPLICABLE", "No trial budget evidence")
        respected = bool(ev.value)
        return self._result(
            "PASS" if respected else "FAIL",
            "Trial budget respected" if respected else "Trial budget EXCEEDED",
            evidence_ids=[ev.evidence_id],
            observed_value=respected,
            threshold=True,
        )


class SelectionUsedValidationOnlyRule(BaseRule):
    rule_code = "SELECTION_USED_VALIDATION_ONLY"
    category = "overfitting"
    severity = RuleSeverity.ERROR

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "selection_used_validation_only")
        if ev is None:
            return self._result("PASS", "No evidence of test-based selection (assumed clean)")
        clean = bool(ev.value)
        return self._result(
            "PASS" if clean else "FAIL",
            "Selection used validation only" if clean else "Selection may have used TEST data",
            evidence_ids=[ev.evidence_id],
            observed_value=clean,
            recommendation="Re-run selection using only VALIDATION metrics" if not clean else None,
        )


class TestNotUsedForDedupRule(BaseRule):
    rule_code = "TEST_NOT_USED_FOR_NUMERIC_DEDUP"
    category = "overfitting"
    severity = RuleSeverity.ERROR

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "test_used_for_dedup")
        if ev is None:
            return self._result("PASS", "No evidence of test-based dedup (assumed clean)")
        used_test = bool(ev.value)
        return self._result(
            "FAIL" if used_test else "PASS",
            "Test data used for numeric dedup" if used_test else "Test data not used for dedup",
            evidence_ids=[ev.evidence_id],
            observed_value=used_test,
            recommendation="Numeric dedup must only use TRAIN/VALIDATION factor values" if used_test else None,
        )
