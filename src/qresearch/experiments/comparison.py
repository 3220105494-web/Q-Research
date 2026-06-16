"""Experiment comparison — diffs, compatibility checks, and score regressions."""

from typing import Any

from qresearch.experiments.lineage import LineageGraph
from qresearch.experiments.models import ExperimentComparison, ExperimentSpec
from qresearch.experiments.repository import ExperimentRepository


class ExperimentComparer:
    """Compares experiments for compatibility, regression detection, and reproducibility."""

    def __init__(self, repo: ExperimentRepository, lineage: LineageGraph | None = None):
        self.repo = repo
        self.lineage = lineage

    def compare(self, experiment_id_a: str, experiment_id_b: str) -> ExperimentComparison | None:
        """Compare two experiments in detail.

        Returns None if either experiment is not found.
        """
        exp_a = self.repo.get_experiment(experiment_id_a)
        exp_b = self.repo.get_experiment(experiment_id_b)

        if exp_a is None or exp_b is None:
            return None

        comp = ExperimentComparison(
            experiment_id_a=experiment_id_a,
            experiment_id_b=experiment_id_b,
            compatible=True,
        )

        # Config differences
        config_diff = self._diff_configs(exp_a, exp_b)
        comp.config_differences = config_diff

        # Factor differences
        factor_diff = self._diff_factors(exp_a, exp_b)
        comp.factor_differences = factor_diff

        # Data differences
        data_diff = self._diff_data(exp_a, exp_b)
        comp.data_differences = data_diff

        # Score comparison
        if exp_a.best_score is not None and exp_b.best_score is not None:
            comp.score_differences = {
                "a_best_score": exp_a.best_score,
                "b_best_score": exp_b.best_score,
                "delta": exp_b.best_score - exp_a.best_score,
                "regression": exp_b.best_score < exp_a.best_score,
            }

        # Lineage distance
        if self.lineage and exp_a.factor_hash and exp_b.factor_hash:
            dist = self.lineage.get_lineage_distance(exp_a.factor_hash, exp_b.factor_hash)
            comp.lineage_distance = dist

        # Compatibility determination
        # Data hash differences and backtest differences are blockers
        blocker_diffs = [d for d in config_diff if any(
            keyword in d for keyword in ["data_config", "backtest_config", "cost", "engine"]
        )]
        factor_diff_blockers = [d for d in factor_diff if "factor_hash" in d or "factor_expression" in d]
        if blocker_diffs or factor_diff_blockers:
            comp.compatible = False
        elif config_diff or factor_diff:
            comp.compatible = False  # Any config or factor difference blocks

        return comp

    def check_compatibility(self, experiment_id_a: str, experiment_id_b: str) -> bool:
        """Quick check: are two experiments compatible (comparable)?"""
        comp = self.compare(experiment_id_a, experiment_id_b)
        return comp is not None and comp.compatible

    def detect_regression(
        self, baseline_id: str, candidate_id: str, tolerance: float = 0.0
    ) -> dict[str, Any]:
        """Detect if candidate experiment regresses against baseline.

        Returns dict with regression info.
        """
        comp = self.compare(baseline_id, candidate_id)
        if comp is None:
            return {"error": "Experiment not found", "regression": True}

        if not comp.compatible:
            return {"error": "Experiments not compatible", "regression": True}

        delta = comp.score_differences.get("delta", 0.0)
        is_regression = delta < -tolerance

        return {
            "regression": is_regression,
            "baseline_score": comp.score_differences.get("a_best_score"),
            "candidate_score": comp.score_differences.get("b_best_score"),
            "delta": delta,
            "tolerance": tolerance,
            "config_differences": comp.config_differences,
        }

    def _diff_configs(self, exp_a: ExperimentSpec, exp_b: ExperimentSpec) -> list[str]:
        """Identify configuration differences between two experiments."""
        diffs = []

        config_pairs = [
            ("data_config_hash", exp_a.data_config_hash, exp_b.data_config_hash),
            ("factor_config_hash", exp_a.factor_config_hash, exp_b.factor_config_hash),
            ("evaluation_config_hash", exp_a.evaluation_config_hash, exp_b.evaluation_config_hash),
            ("portfolio_config_hash", exp_a.portfolio_config_hash, exp_b.portfolio_config_hash),
            ("backtest_config_hash", exp_a.backtest_config_hash, exp_b.backtest_config_hash),
            ("validation_config_hash", exp_a.validation_config_hash, exp_b.validation_config_hash),
        ]

        for name, val_a, val_b in config_pairs:
            if val_a != val_b:
                diffs.append(f"{name}: {val_a[:8] if val_a else 'none'} -> {val_b[:8] if val_b else 'none'}")

        if exp_a.max_trials != exp_b.max_trials:
            diffs.append(f"max_trials: {exp_a.max_trials} -> {exp_b.max_trials}")
        if exp_a.min_valid_dates != exp_b.min_valid_dates:
            diffs.append(f"min_valid_dates: {exp_a.min_valid_dates} -> {exp_b.min_valid_dates}")

        return diffs

    def _diff_factors(self, exp_a: ExperimentSpec, exp_b: ExperimentSpec) -> list[str]:
        """Identify factor expression differences."""
        diffs = []
        if exp_a.factor_expression != exp_b.factor_expression:
            diffs.append("factor_expression")
        if exp_a.factor_hash != exp_b.factor_hash:
            diffs.append("factor_hash")
        return diffs

    def _diff_data(self, exp_a: ExperimentSpec, exp_b: ExperimentSpec) -> list[str]:
        """Identify data configuration differences."""
        diffs = []
        if exp_a.data_config_hash != exp_b.data_config_hash:
            diffs.append("data_config_hash")
        return diffs
