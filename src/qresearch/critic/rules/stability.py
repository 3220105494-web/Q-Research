"""Stability rules."""
from qresearch.critic.models import RuleSeverity
from qresearch.critic.rules.base import BaseRule


class TrainToValidationStabilityRule(BaseRule):
    rule_code = "TRAIN_TO_VALIDATION_STABILITY"
    category = "stability"
    severity = RuleSeverity.ERROR

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "train_to_validation_drop")
        if ev is None:
            return self._result("NOT_APPLICABLE", "No train-to-validation stability evidence")
        drop = abs(float(ev.value))
        stable = drop <= config.max_validation_to_test_absolute_drop
        return self._result(
            "PASS" if stable else "FAIL",
            f"Train→Validation drop: {drop:.4f} (max: {config.max_validation_to_test_absolute_drop:.4f})",
            evidence_ids=[ev.evidence_id],
            observed_value=drop,
            threshold=config.max_validation_to_test_absolute_drop,
            comparison="<=",
        )


class ValidationToTestStabilityRule(BaseRule):
    rule_code = "VALIDATION_TO_TEST_STABILITY"
    category = "stability"
    severity = RuleSeverity.ERROR

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "validation_to_test_drop")
        if ev is None:
            return self._result("NOT_APPLICABLE", "No validation-to-test evidence")
        drop = abs(float(ev.value))
        stable = drop <= config.max_validation_to_test_absolute_drop
        return self._result(
            "PASS" if stable else "FAIL",
            f"Validation→Test absolute drop: {drop:.4f} (max: {config.max_validation_to_test_absolute_drop:.4f})",
            evidence_ids=[ev.evidence_id],
            observed_value=drop,
            threshold=config.max_validation_to_test_absolute_drop,
            comparison="<=",
        )


class NoTestSignFlipRule(BaseRule):
    rule_code = "NO_TEST_SIGN_FLIP"
    category = "stability"
    severity = RuleSeverity.ERROR

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "test_sign_flip")
        if ev is None:
            return self._result("NOT_APPLICABLE", "No sign flip evidence (test not yet run)")
        flipped = bool(ev.value)
        return self._result(
            "FAIL" if flipped else "PASS",
            "Test sign flipped relative to validation" if flipped else "No test sign flip — direction preserved",
            evidence_ids=[ev.evidence_id],
            observed_value=flipped,
            threshold=False,
            recommendation="Direction reversal suggests regime shift or overfitting" if flipped else None,
        )


class FoldCompletionRatioRule(BaseRule):
    rule_code = "FOLD_COMPLETION_RATIO"
    category = "stability"
    severity = RuleSeverity.WARNING

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "fold_completion_ratio")
        if ev is None:
            return self._result("NOT_APPLICABLE", "No fold completion ratio evidence")
        ratio = float(ev.value)
        failure_ratio = 1.0 - ratio
        acceptable = failure_ratio <= config.max_fold_failure_ratio
        return self._result(
            "PASS" if acceptable else "FAIL",
            f"Fold completion: {ratio:.1%} (max failure: {config.max_fold_failure_ratio:.1%})",
            evidence_ids=[ev.evidence_id],
            observed_value=failure_ratio,
            threshold=config.max_fold_failure_ratio,
            comparison="<=",
        )
