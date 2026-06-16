"""Critic service — orchestrates evidence collection, rule evaluation, and reporting."""
from typing import Any

from qresearch.critic.engine import CriticEngine
from qresearch.critic.evidence import EvidenceCollector
from qresearch.critic.models import (
    CriticArtifact,
    CriticConfig,
    CriticMode,
    EvidenceScope,
)
from qresearch.critic.rendering import render_html, render_markdown
from qresearch.critic.reports import build_report_model
from qresearch.critic.rules.data_quality import (
    DataBlockingIssuesZeroRule,
    DataContentHashVerifiedRule,
    DataDateCoverageSufficientRule,
    DatasetReadyRule,
)
from qresearch.critic.rules.execution import (
    CostBurdenAcceptableRule,
    EntryFillRatioAcceptableRule,
    TurnoverAcceptableRule,
)
from qresearch.critic.rules.factor_behavior import (
    TestDirectionSupportedRule,
    ValidationDirectionSupportedRule,
)
from qresearch.critic.rules.leakage import (
    FactorLeakageScanCleanRule,
    TestAccessAfterFreezeRule,
    TrainValidationTestNonOverlapRule,
)
from qresearch.critic.rules.overfitting import (
    SelectionUsedValidationOnlyRule,
    TestNotUsedForDedupRule,
    TrialBudgetRespectedRule,
)
from qresearch.critic.rules.reproducibility import (
    ArtifactHashesMatchRule,
    GitCommitRecordedRule,
)
from qresearch.critic.rules.stability import (
    FoldCompletionRatioRule,
    NoTestSignFlipRule,
    TrainToValidationStabilityRule,
    ValidationToTestStabilityRule,
)
from qresearch.critic.rules.statistics import (
    ICRankICDefinedRule,
    PairCoverageSufficientRule,
    ValidDateCountSufficientRule,
)

DEFAULT_RULES = [
    # Data quality
    DatasetReadyRule(),
    DataBlockingIssuesZeroRule(),
    DataContentHashVerifiedRule(),
    DataDateCoverageSufficientRule(),
    # Leakage
    FactorLeakageScanCleanRule(),
    TrainValidationTestNonOverlapRule(),
    TestAccessAfterFreezeRule(),
    # Statistics
    ValidDateCountSufficientRule(),
    PairCoverageSufficientRule(),
    ICRankICDefinedRule(),
    # Factor behavior
    ValidationDirectionSupportedRule(),
    TestDirectionSupportedRule(),
    # Stability
    TrainToValidationStabilityRule(),
    ValidationToTestStabilityRule(),
    NoTestSignFlipRule(),
    FoldCompletionRatioRule(),
    # Execution
    CostBurdenAcceptableRule(),
    TurnoverAcceptableRule(),
    EntryFillRatioAcceptableRule(),
    # Overfitting
    TrialBudgetRespectedRule(),
    SelectionUsedValidationOnlyRule(),
    TestNotUsedForDedupRule(),
    # Reproducibility
    ArtifactHashesMatchRule(),
    GitCommitRecordedRule(),
]


class CriticService:
    """Orchestrates the full critic pipeline."""

    def __init__(self, config: CriticConfig | None = None, rules: list | None = None):
        self.config = config or CriticConfig()
        self.rules = rules or list(DEFAULT_RULES)

    def run(
        self,
        experiment_id: str,
        mode: CriticMode,
        evidence_values: dict[str, Any] | None = None,
        factor_expression: str = "",
        hypothesis: str = "",
    ) -> dict[str, Any]:
        """Run the critic pipeline: collect evidence → evaluate rules → compute decision → build report.

        Returns dict with critic_id, decision, report, and artifact paths.
        """
        evidence_values = evidence_values or {}

        # 1. Collect evidence
        collector = EvidenceCollector(mode)
        for scope_str, metrics in _default_evidence_map.items():
            scope = EvidenceScope(scope_str)
            for metric_name in metrics:
                key = f"{scope_str}:{metric_name}"
                if key in evidence_values:
                    collector.collect(
                        source_type="inline",
                        source_id=experiment_id,
                        scope=scope,
                        metric_name=metric_name,
                        value=evidence_values[key],
                    )

        evidence = collector.get_all()

        # 2. Evaluate rules
        engine = CriticEngine(self.rules, self.config, mode)
        rule_results, decision = engine.evaluate(evidence, experiment_id)

        # 3. Build report
        report = build_report_model(
            experiment_id=experiment_id,
            critic_decision=decision,
            rule_results=rule_results,
            evidence=evidence,
            config=self.config,
            factor_expression=factor_expression,
            hypothesis=hypothesis,
        )

        # 4. Render reports
        markdown_content = render_markdown(report)
        html_content = render_html(report)
        json_content = report.model_dump_json(indent=2)

        # 5. Build artifact
        artifact = CriticArtifact(
            critic_id=decision.critic_id,
            experiment_id=experiment_id,
            mode=mode.value,
            critic_config_hash=decision.critic_config_hash,
            ruleset_version=self.config.ruleset_version,
            evidence_hash=decision.evidence_hash,
            decision=decision.decision or "N/A",
            blocking_rule_codes=decision.blocking_rule_codes,
            failed_rule_codes=decision.failed_rule_codes,
            warning_rule_codes=decision.warning_rule_codes,
            rule_results=[r.model_dump() for r in rule_results],
            code_version="",
        )

        return {
            "critic_id": decision.critic_id,
            "experiment_id": experiment_id,
            "mode": mode.value,
            "decision": decision.decision,
            "blocking_rule_codes": decision.blocking_rule_codes,
            "failed_rule_codes": decision.failed_rule_codes,
            "warning_rule_codes": decision.warning_rule_codes,
            "evidence_hash": decision.evidence_hash,
            "ruleset_version": self.config.ruleset_version,
            "report_json": json_content,
            "report_markdown": markdown_content,
            "report_html": html_content,
            "rule_results": [r.model_dump() for r in rule_results],
            "artifact": artifact.model_dump(),
        }


# Default evidence map — which metrics to collect per scope
_default_evidence_map: dict[str, list[str]] = {
    "DATA": ["dataset_ready", "blocking_issues_count", "data_content_hash_match",
             "valid_dates", "valid_dates_count"],
    "TRAIN": ["directional_rank_ic", "mean_rank_ic", "pair_coverage",
              "train_to_validation_drop", "trial_budget_respected"],
    "VALIDATION": ["directional_rank_ic", "mean_rank_ic", "pair_coverage",
                   "selection_used_validation_only"],
    "TEST": ["directional_rank_ic", "mean_rank_ic", "validation_to_test_drop",
             "test_sign_flip", "test_used_for_dedup", "test_accessed_after_freeze"],
    "SYSTEM": ["git_commit", "artifact_hashes_match", "split_overlap",
               "fold_completion_ratio", "total_cost_to_gross_pnl_ratio",
               "average_one_way_turnover", "entry_fill_ratio"],
}
