"""Execution and backtest rules."""
from qresearch.critic.models import RuleSeverity
from qresearch.critic.rules.base import BaseRule


class CostBurdenAcceptableRule(BaseRule):
    rule_code = "COST_BURDEN_ACCEPTABLE"
    category = "execution"
    severity = RuleSeverity.ERROR

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "total_cost_to_gross_pnl_ratio")
        if ev is None:
            return self._result("NOT_APPLICABLE", "No cost burden evidence")
        ratio = float(ev.value)
        acceptable = ratio <= config.max_total_cost_to_gross_pnl_ratio
        return self._result(
            "PASS" if acceptable else "FAIL",
            f"Total cost / gross PnL: {ratio:.4f} (max: {config.max_total_cost_to_gross_pnl_ratio:.4f})",
            evidence_ids=[ev.evidence_id],
            observed_value=ratio,
            threshold=config.max_total_cost_to_gross_pnl_ratio,
            comparison="<=",
            recommendation="Costs exceed threshold — review turnover and execution" if not acceptable else None,
        )


class TurnoverAcceptableRule(BaseRule):
    rule_code = "TURNOVER_ACCEPTABLE"
    category = "execution"
    severity = RuleSeverity.WARNING

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "average_one_way_turnover")
        if ev is None:
            return self._result("NOT_APPLICABLE", "No turnover evidence")
        turnover = float(ev.value)
        acceptable = turnover <= config.max_average_one_way_turnover
        return self._result(
            "PASS" if acceptable else "FAIL",
            f"Average one-way turnover: {turnover:.4f} (max: {config.max_average_one_way_turnover:.4f})",
            evidence_ids=[ev.evidence_id],
            observed_value=turnover,
            threshold=config.max_average_one_way_turnover,
            comparison="<=",
        )


class EntryFillRatioAcceptableRule(BaseRule):
    rule_code = "ENTRY_FILL_RATIO_ACCEPTABLE"
    category = "execution"
    severity = RuleSeverity.WARNING

    def evaluate(self, evidence, config):
        ev = self._find_evidence(evidence, "entry_fill_ratio")
        if ev is None:
            return self._result("NOT_APPLICABLE", "No fill ratio evidence")
        ratio = float(ev.value)
        acceptable = ratio >= config.min_entry_fill_ratio
        return self._result(
            "PASS" if acceptable else "FAIL",
            f"Entry fill ratio: {ratio:.3f} (min: {config.min_entry_fill_ratio:.3f})",
            evidence_ids=[ev.evidence_id],
            observed_value=ratio,
            threshold=config.min_entry_fill_ratio,
            comparison=">=",
        )
