"""Report generation — creates structured reports from critic results."""
from datetime import UTC, datetime
from typing import Any

from qresearch.critic.models import (
    CriticConfig,
    CriticDecision,
    CriticMode,
    DecisionOutcome,
    EvidenceRecord,
    ReportModel,
    RuleResult,
)


def build_report_model(
    experiment_id: str,
    critic_decision: CriticDecision,
    rule_results: list[RuleResult],
    evidence: list[EvidenceRecord],
    config: CriticConfig,
    factor_expression: str = "",
    hypothesis: str = "",
) -> ReportModel:
    """Build a structured ReportModel from critic evaluation results."""

    is_pre_test = critic_decision.mode == CriticMode.PRE_TEST.value

    # Executive summary
    if critic_decision.decision == DecisionOutcome.READY_FOR_TEST.value:
        summary = "Pre-test evaluation complete. The experiment has passed all blocking rules and is ready for test execution."
    elif critic_decision.decision == DecisionOutcome.PASS.value:
        summary = "Final review complete. The research hypothesis is supported by the observed evidence within the tested configuration."
    elif DecisionOutcome.PASS_WITH_WARNINGS.value in (critic_decision.decision or ""):
        summary = "The experiment passes with warnings. Some metrics are below ideal thresholds — see warnings for details."
    elif DecisionOutcome.BLOCKED.value in (critic_decision.decision or ""):
        summary = "The experiment is BLOCKED. Critical issues must be resolved before proceeding."
    elif DecisionOutcome.REJECT.value in (critic_decision.decision or ""):
        summary = "The experiment is REJECTED. The evidence does not support the hypothesis within the tested configuration."
    else:
        summary = "Evidence is insufficient to reach a conclusion. Additional data or trials may be needed."

    # Rule matrix
    rule_matrix = [
        {
            "rule_code": r.rule_code,
            "category": r.category,
            "status": r.status,
            "severity": r.severity,
            "observed": str(r.observed_value) if r.observed_value is not None else "N/A",
            "threshold": str(r.threshold) if r.threshold is not None else "N/A",
            "evidence": ",".join(r.evidence_ids[:3]) if r.evidence_ids else "N/A",
            "message": r.message,
        }
        for r in rule_results
    ]

    # Separate rules by category for report sections
    test_results_section = []
    if not is_pre_test:
        for r in rule_results:
            if "test" in r.rule_code.lower() or r.category in ("stability", "factor_behavior"):
                test_results_section.append({
                    "rule": r.rule_code, "status": r.status, "message": r.message,
                })

    return ReportModel(
        critic_id=critic_decision.critic_id,
        experiment_id=experiment_id,
        decision=critic_decision.decision or "N/A",
        mode=critic_decision.mode or "N/A",
        executive_summary=summary,
        hypothesis=hypothesis or "Factor mining research hypothesis — see experiment specification",
        factor_definition=factor_expression or "See experiment specification",
        factor_lineage=f"Experiment: {experiment_id}",
        data_quality=[r for r in rule_matrix if r["category"] == "data_quality"],
        leakage_rules=[r for r in rule_matrix if r["category"] == "leakage"],
        train_diagnostics=[],
        validation_diagnostics=[],
        candidate_selection={},
        test_results=test_results_section if not is_pre_test else [],
        stability_diagnostics=[r for r in rule_matrix if r["category"] == "stability"],
        portfolio_execution={},
        costs={},
        failure_memory=[],
        reproducibility=[r for r in rule_matrix if r["category"] == "reproducibility"],
        rule_matrix=rule_matrix,
        final_decision=critic_decision.decision or "N/A",
        known_limitations=[
            "Results are conditional on the selected data period and universe",
            "Cost model may not capture all real-world friction",
            "This is a research evaluation, not a trading recommendation",
        ],
        artifact_references=[critic_decision.critic_id],
        generated_at=datetime.now(UTC).isoformat(),
    )


def report_model_to_dict(report: ReportModel) -> dict[str, Any]:
    """Serialize ReportModel to dict for JSON output."""
    return report.model_dump()
