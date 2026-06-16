"""Factor behavior rules."""
from qresearch.critic.models import RuleSeverity
from qresearch.critic.rules.base import BaseRule


class ValidationDirectionSupportedRule(BaseRule):
    rule_code = "VALIDATION_DIRECTION_SUPPORTED"
    category = "factor_behavior"
    severity = RuleSeverity.ERROR

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "directional_rank_ic", scope="VALIDATION")
        if ev is None:
            return self._result("INCONCLUSIVE", "No validation directional RankIC available")
        directional_ic = float(ev.value)
        supported = directional_ic > config.min_validation_directional_rank_ic
        return self._result(
            "PASS" if supported else "FAIL",
            f"Val directional RankIC: {directional_ic:.4f} (min: {config.min_validation_directional_rank_ic:.4f})",
            evidence_ids=[ev.evidence_id],
            observed_value=directional_ic,
            threshold=config.min_validation_directional_rank_ic,
            comparison=">",
        )


class TestDirectionSupportedRule(BaseRule):
    rule_code = "TEST_DIRECTION_SUPPORTED"
    category = "factor_behavior"
    severity = RuleSeverity.ERROR

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "directional_rank_ic", scope="TEST")
        if ev is None:
            return self._result("NOT_APPLICABLE", "Test directional RankIC not available (PRE_TEST or incomplete)")
        directional_ic = float(ev.value)
        supported = directional_ic > config.min_test_directional_rank_ic
        return self._result(
            "PASS" if supported else "FAIL",
            f"Test directional RankIC: {directional_ic:.4f} (min: {config.min_test_directional_rank_ic:.4f})",
            evidence_ids=[ev.evidence_id],
            observed_value=directional_ic,
            threshold=config.min_test_directional_rank_ic,
            comparison=">",
        )
