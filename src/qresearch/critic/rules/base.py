"""Base rule class for all critic rules."""
from abc import ABC, abstractmethod

from qresearch.critic.models import (
    CriticConfig,
    EvidenceRecord,
    RuleResult,
    RuleSeverity,
)


class BaseRule(ABC):
    """Abstract base for all critic rules."""

    rule_code: str
    category: str
    severity: RuleSeverity = RuleSeverity.INFO
    rule_version: str = "1.0"

    def __init__(self) -> None:
        pass

    @abstractmethod
    def evaluate(
        self,
        evidence: list[EvidenceRecord],
        config: CriticConfig,
    ) -> RuleResult:
        """Evaluate this rule against collected evidence."""
        ...

    def _result(
        self,
        status: str,
        message: str = "",
        evidence_ids: list[str] | None = None,
        observed_value: object = None,
        threshold: object = None,
        comparison: str | None = None,
        recommendation: str | None = None,
    ) -> RuleResult:
        return RuleResult(
            rule_code=self.rule_code,
            rule_version=self.rule_version,
            category=self.category,
            status=status,  # type: ignore[arg-type]  # str Literal validated at runtime
            severity=self.severity.value,
            message=message,
            evidence_ids=evidence_ids or [],
            observed_value=observed_value,
            threshold=threshold,
            comparison=comparison,
            recommendation=recommendation,
        )

    def _find_evidence(
        self, evidence: list[EvidenceRecord], metric_name: str, scope: str | None = None
    ) -> EvidenceRecord | None:
        for e in evidence:
            if e.metric_name == metric_name:
                if scope is None or e.scope == scope:
                    return e
        return None

    def _find_all_evidence(
        self, evidence: list[EvidenceRecord], metric_name: str, scope: str | None = None
    ) -> list[EvidenceRecord]:
        results = []
        for e in evidence:
            if e.metric_name == metric_name:
                if scope is None or e.scope == scope:
                    results.append(e)
        return results
