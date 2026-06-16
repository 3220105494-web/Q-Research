"""Critic rule engine — evaluates all rules against collected evidence."""
from typing import Any

from qresearch.critic.hashing import compute_critic_id, evidence_hash
from qresearch.critic.models import (
    CriticConfig,
    CriticDecision,
    CriticMode,
    DecisionOutcome,
    EvidenceRecord,
    RuleResult,
    RuleSeverity,
    RuleStatus,
)
from qresearch.critic.rules.base import BaseRule


class CriticEngine:
    """Deterministic rule evaluation engine. Executes all registered rules
    and computes a decision based on the priority hierarchy."""

    def __init__(
        self,
        rules: list[BaseRule],
        config: CriticConfig,
        mode: CriticMode,
    ):
        self.rules = rules
        self.config = config
        self.mode = mode

    def evaluate(
        self,
        evidence: list[EvidenceRecord],
        experiment_id: str,
    ) -> tuple[list[RuleResult], CriticDecision]:
        """Evaluate all rules and compute a decision.

        Returns (rule_results, decision).
        """
        # Evaluate all rules
        rule_results: list[RuleResult] = []
        for rule in self.rules:
            try:
                result = rule.evaluate(evidence, self.config)
            except Exception as exc:
                result = RuleResult(
                    rule_code=rule.rule_code,
                    rule_version=rule.rule_version,
                    category=rule.category,
                    status=RuleStatus.INCONCLUSIVE.value,
                    severity=rule.severity.value,
                    message=f"Rule evaluation failed: {exc}",
                )
            rule_results.append(result)

        # Compute decision
        decision = self._compute_decision(rule_results, evidence, experiment_id)
        return rule_results, decision

    def _compute_decision(
        self,
        rule_results: list[RuleResult],
        evidence: list[EvidenceRecord],
        experiment_id: str,
    ) -> CriticDecision:
        """Compute final decision from rule results using priority hierarchy."""
        blocking_codes = [
            r.rule_code for r in rule_results
            if r.status == RuleStatus.FAIL.value and r.severity == RuleSeverity.BLOCKING.value
        ]
        failed_codes = [
            r.rule_code for r in rule_results
            if r.status == RuleStatus.FAIL.value and r.severity != RuleSeverity.BLOCKING.value
        ]
        warning_codes = [
            r.rule_code for r in rule_results
            if r.status == RuleStatus.WARN.value
        ]

        # Decision priority hierarchy
        if self.mode == CriticMode.PRE_TEST:
            if blocking_codes:
                decision_outcome = DecisionOutcome.BLOCKED
            elif any(r.status == RuleStatus.INCONCLUSIVE.value and r.severity in (
                RuleSeverity.BLOCKING.value, RuleSeverity.ERROR.value,
            ) for r in rule_results):
                decision_outcome = DecisionOutcome.INCONCLUSIVE
            elif failed_codes:
                decision_outcome = DecisionOutcome.REJECT
            elif warning_codes:
                decision_outcome = DecisionOutcome.PASS_WITH_WARNINGS
            else:
                decision_outcome = DecisionOutcome.READY_FOR_TEST
        else:
            # FINAL_REVIEW
            if blocking_codes:
                decision_outcome = DecisionOutcome.REJECT
            elif any(r.status == RuleStatus.INCONCLUSIVE.value and r.severity in (
                RuleSeverity.BLOCKING.value, RuleSeverity.ERROR.value,
            ) for r in rule_results):
                decision_outcome = DecisionOutcome.INCONCLUSIVE
            elif failed_codes:
                decision_outcome = DecisionOutcome.REJECT
            elif warning_codes:
                decision_outcome = DecisionOutcome.PASS_WITH_WARNINGS
            else:
                decision_outcome = DecisionOutcome.PASS

        # Compute hashes
        evidence_dicts = [
            {"evidence_id": r.evidence_id, "scope": r.scope,
             "metric_name": r.metric_name, "value": str(r.value), "content_hash": r.content_hash}
            for r in evidence
        ]
        ev_hash = evidence_hash(evidence_dicts)
        config_dict = self.config.model_dump()
        config_hash_val = _config_hash(config_dict)

        critic_id = compute_critic_id(
            experiment_id, self.mode.value, config_hash_val,
            self.config.ruleset_version, ev_hash,
        )

        return CriticDecision(
            critic_id=critic_id,
            experiment_id=experiment_id,
            mode=self.mode.value,
            decision=decision_outcome.value,
            blocking_rule_codes=blocking_codes,
            failed_rule_codes=failed_codes,
            warning_rule_codes=warning_codes,
            evidence_hash=ev_hash,
            critic_config_hash=config_hash_val,
            ruleset_version=self.config.ruleset_version,
        )


def _config_hash(config_dict: dict[str, Any]) -> str:
    import hashlib
    h = hashlib.sha256()
    for k, v in sorted(config_dict.items()):
        h.update(f"{k}={v}".encode())
    return h.hexdigest()[:16]
