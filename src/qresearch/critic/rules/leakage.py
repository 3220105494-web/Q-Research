"""Leakage and time-semantics rules."""
from qresearch.critic.models import RuleSeverity
from qresearch.critic.rules.base import BaseRule


class FactorLeakageScanCleanRule(BaseRule):
    rule_code = "FACTOR_LEAKAGE_SCAN_CLEAN"
    category = "leakage"
    severity = RuleSeverity.BLOCKING

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "leakage_issues")
        if ev is None:
            return self._result("NOT_APPLICABLE", "No leakage scan evidence")
        issues = list(ev.value) if isinstance(ev.value, list) else []
        clean = len(issues) == 0
        return self._result(
            "PASS" if clean else "FAIL",
            "No leakage issues detected" if clean else f"Leakage issues found: {issues}",
            evidence_ids=[ev.evidence_id],
            observed_value=len(issues),
            threshold=0,
            recommendation="Fix all leakage issues — cannot proceed with future-aware features" if not clean else None,
        )


class TrainValidationTestNonOverlapRule(BaseRule):
    rule_code = "TRAIN_VALIDATION_TEST_NON_OVERLAP"
    category = "leakage"
    severity = RuleSeverity.BLOCKING

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "split_overlap")
        if ev is None:
            return self._result("NOT_APPLICABLE", "No split overlap evidence")
        has_overlap = bool(ev.value)  # True means overlap exists
        return self._result(
            "PASS" if not has_overlap else "FAIL",
            "Train/Val/Test non-overlapping" if not has_overlap else "Split overlap — temporal leakage risk",
            evidence_ids=[ev.evidence_id],
            observed_value=has_overlap,
            threshold=False,
            recommendation="Review calendar split configuration" if has_overlap else None,
        )


class TestAccessAfterFreezeRule(BaseRule):
    rule_code = "TEST_ACCESS_AFTER_FREEZE"
    category = "leakage"
    severity = RuleSeverity.BLOCKING

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "test_accessed_after_freeze")
        if ev is None:
            return self._result("PASS", "No evidence of test access after freeze (assumed clean)")
        accessed = bool(ev.value)
        return self._result(
            "FAIL" if accessed else "PASS",
            "Test data accessed after selection freeze" if accessed else "Test data not accessed after freeze",
            evidence_ids=[ev.evidence_id],
            observed_value=accessed,
            threshold=False,
            recommendation="Reset selection and re-run without test access" if accessed else None,
        )
