"""Reproduction manifests — ensures experiments can be exactly reproduced."""
import uuid
from datetime import UTC, datetime
from typing import Any

from qresearch.experiments.models import (
    ExperimentSpec,
    ReproductionManifest,
    TrialRecord,
)
from qresearch.experiments.repository import ExperimentRepository


class ReproductionManager:
    """Creates and verifies reproduction manifests."""

    def __init__(self, repo: ExperimentRepository):
        self.repo = repo

    def create_manifest(
        self,
        experiment: ExperimentSpec,
        trials: list[TrialRecord],
        data_source: str = "",
    ) -> ReproductionManifest:
        """Create a reproduction manifest from an executed experiment.

        The manifest captures everything needed to reproduce results:
        - Full config snapshot
        - Factor expression
        - Data source
        - Required artifacts
        - Step sequence
        - Expected outputs
        """
        manifest = ReproductionManifest(
            manifest_id=_new_manifest_id(),
            experiment_id=experiment.experiment_id,
            config_snapshot={
                "data_hash": experiment.data_config_hash,
                "factor_hash": experiment.factor_hash,
                "evaluation_hash": experiment.evaluation_config_hash,
                "portfolio_hash": experiment.portfolio_config_hash,
                "backtest_hash": experiment.backtest_config_hash,
                "validation_hash": experiment.validation_config_hash,
                "max_trials": experiment.max_trials,
                "min_valid_dates": experiment.min_valid_dates,
            },
            factor_expression=experiment.factor_expression,
            data_source=data_source,
            required_artifacts=self._collect_artifacts(trials),
            step_sequence=[
                "Load data from data_source",
                "Parse factor expression",
                "Evaluate factor values",
                "Generate forward labels",
                "Compute daily IC/RankIC",
                "Build portfolio plan",
                "Run deterministic backtest",
                f"Run walk-forward validation ({experiment.max_trials} trials)",
            ],
            expected_outputs={
                "best_score": experiment.best_score,
                "best_trial_id": experiment.best_trial_id,
                "trial_count": experiment.trial_count,
            },
            created_at=datetime.now(UTC).isoformat(),
        )

        self.repo.save_manifest(manifest)
        return manifest

    def verify(
        self,
        manifest_id: str,
        actual_results: dict[str, Any],
        tolerance: float = 1e-6,
    ) -> dict[str, Any]:
        """Verify reproduction results against a manifest.

        Args:
            manifest_id: The manifest to verify against.
            actual_results: Dict with actual reproduced outputs.
            tolerance: Acceptable numeric deviation.

        Returns dict with verification result.
        """
        manifest = self._get_manifest_by_id(manifest_id)
        if manifest is None:
            return {"verified": False, "error": "Manifest not found"}

        issues = []
        expected = manifest.expected_outputs

        # Check trial count
        if "trial_count" in expected and "trial_count" in actual_results:
            if expected["trial_count"] != actual_results["trial_count"]:
                issues.append(f"trial_count: expected {expected['trial_count']}, got {actual_results['trial_count']}")

        # Check best score
        if "best_score" in expected and expected["best_score"] is not None:
            actual_score = actual_results.get("best_score")
            if actual_score is None:
                issues.append("best_score: missing")
            elif abs(expected["best_score"] - actual_score) > tolerance:
                issues.append(
                    f"best_score: expected {expected['best_score']}, got {actual_score}"
                )

        verified = len(issues) == 0
        manifest.verified = verified
        manifest.verified_at = datetime.now(UTC).isoformat()
        manifest.verification_result = "pass" if verified else f"issues: {'; '.join(issues)}"
        self.repo.save_manifest(manifest)

        return {
            "verified": verified,
            "manifest_id": manifest_id,
            "experiment_id": manifest.experiment_id,
            "issues": issues,
            "tolerance": tolerance,
        }

    def get_manifest(self, experiment_id: str) -> ReproductionManifest | None:
        """Get the reproduction manifest for an experiment."""
        return self.repo.get_manifest(experiment_id)

    def _collect_artifacts(self, trials: list[TrialRecord]) -> list[str]:
        """Collect all artifact IDs referenced by trials."""
        artifacts: list[str] = []
        for t in trials:
            artifacts.extend(t.artifacts)
        return list(dict.fromkeys(artifacts))

    def _get_manifest_by_id(self, manifest_id: str) -> ReproductionManifest | None:
        rows = self.repo.conn.execute(
            "SELECT * FROM reproduction_manifests WHERE manifest_id = ?", [manifest_id]
        ).fetchall()
        if not rows:
            return None
        return self.repo._row_to_manifest(rows[0])


def _new_manifest_id() -> str:
    return f"manifest_{uuid.uuid4().hex[:12]}"
