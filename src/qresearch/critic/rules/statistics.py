"""Statistical sufficiency rules."""
from qresearch.critic.models import RuleSeverity
from qresearch.critic.rules.base import BaseRule


class ValidDateCountSufficientRule(BaseRule):
    rule_code = "VALID_DATE_COUNT_SUFFICIENT"
    category = "statistics"
    severity = RuleSeverity.WARNING

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "valid_dates_count")
        if ev is None:
            return self._result("INCONCLUSIVE", "No valid date count available")
        count = int(ev.value)
        sufficient = count >= config.min_valid_dates
        return self._result(
            "PASS" if sufficient else "FAIL",
            f"Valid dates: {count} (min: {config.min_valid_dates})",
            evidence_ids=[ev.evidence_id],
            observed_value=count,
            threshold=config.min_valid_dates,
            comparison=">=",
        )


class PairCoverageSufficientRule(BaseRule):
    rule_code = "PAIR_COVERAGE_SUFFICIENT"
    category = "statistics"
    severity = RuleSeverity.WARNING

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "pair_coverage")
        if ev is None:
            return self._result("NOT_APPLICABLE", "No pair coverage evidence")
        coverage = float(ev.value)
        sufficient = coverage >= config.min_pair_coverage
        return self._result(
            "PASS" if sufficient else "FAIL",
            f"Pair coverage: {coverage:.3f} (min: {config.min_pair_coverage:.3f})",
            evidence_ids=[ev.evidence_id],
            observed_value=coverage,
            threshold=config.min_pair_coverage,
            comparison=">=",
        )


class ICRankICDefinedRule(BaseRule):
    rule_code = "IC_RANK_IC_DEFINED"
    category = "statistics"
    severity = RuleSeverity.ERROR

    def evaluate(self, evidence, config):
        ic_ev = self._find_evidence(evidence, "mean_rank_ic")
        if ic_ev is None:
            return self._result("INCONCLUSIVE", "No RankIC evidence — insufficient data or constant factor")
        return self._result(
            "PASS",
            f"RankIC defined: {ic_ev.value}",
            evidence_ids=[ic_ev.evidence_id],
            observed_value=ic_ev.value,
        )
