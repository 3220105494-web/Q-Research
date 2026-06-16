"""Trial cache — avoids redundant computation via input hash + artifact integrity."""
import uuid
from datetime import UTC, datetime
from typing import Any

from qresearch.experiments.models import (
    CacheIntegrityError,
    TrialRecord,
    TrialStatus,
)
from qresearch.experiments.repository import ExperimentRepository


class TrialCache:
    """Caches trial results indexed by input hash, with artifact integrity verification."""

    def __init__(self, repo: ExperimentRepository, artifact_dir: str | None = None):
        self.repo = repo
        self.artifact_dir = artifact_dir or "data/artifacts"
        self.hit_count = 0
        self.miss_count = 0

    def lookup(self, input_hash: str) -> TrialRecord | None:
        """Check if a trial with this input hash has already been computed."""
        return self.repo.find_trial_by_input_hash(input_hash)

    def create_cached_trial(
        self, experiment_id: str, trial_index: int,
        input_hash: str, cached_from: TrialRecord,
        verify_artifacts: bool = True,
    ) -> TrialRecord:
        """Create a new trial record that reuses a cached result.

        Validates artifact integrity before creating the cache hit.
        Raises CacheIntegrityError if artifacts are corrupted.
        """
        if verify_artifacts and cached_from.artifacts:
            self._verify_artifacts(cached_from)

        cached_trial = TrialRecord(
            trial_id=_new_trial_id(),
            experiment_id=experiment_id,
            trial_index=trial_index,
            status=TrialStatus.CACHED,
            input_hash=input_hash,
            config_snapshot=cached_from.config_snapshot,
            candidate_id=cached_from.candidate_id,
            train_score=cached_from.train_score,
            validation_score=cached_from.validation_score,
            test_score=cached_from.test_score,
            scores=cached_from.scores,
            artifacts=cached_from.artifacts,
            cached_from_trial_id=cached_from.trial_id,
            cache_hit=True,
            created_at=datetime.now(UTC).isoformat(),
        )
        self.hit_count += 1
        return cached_trial

    def _verify_artifacts(self, trial: TrialRecord) -> None:
        """Verify that all artifacts referenced by a trial exist and are intact."""
        import os

        for artifact_path in trial.artifacts:
            full_path = os.path.join(self.artifact_dir, artifact_path)
            if not os.path.exists(full_path):
                raise CacheIntegrityError(
                    f"ARTIFACT_CORRUPTED: Missing artifact {artifact_path} for trial {trial.trial_id}"
                )
            actual_size = os.path.getsize(full_path)
            # We check existence and size — content hash check requires the ArtifactRef record
            if actual_size == 0:
                raise CacheIntegrityError(
                    f"ARTIFACT_CORRUPTED: Zero-size artifact {artifact_path} for trial {trial.trial_id}"
                )

    def save(self, trial: TrialRecord) -> None:
        self.repo.save_trial(trial)

    def reset_counts(self) -> None:
        self.hit_count = 0
        self.miss_count = 0


def compute_full_cache_key(
    experiment_id: str,
    candidate_id: str,
    stage: str,
    fold_id: int,
    dataset_content_hash: str,
    factor_hash: str,
    evaluation_config_hash: str = "",
    portfolio_config_hash: str = "",
    backtest_config_hash: str = "",
    walk_forward_config_hash: str = "",
    code_version: str = "",
    environment_hash: str = "",
    factor_engine_version: str = "",
    evaluation_engine_version: str = "",
    backtest_engine_version: str = "",
    validation_engine_version: str = "",
) -> dict[str, Any]:
    """Compute the complete cache key — all fields that must match for a cache hit.
    Includes stage to ensure TRAIN != VALIDATION != TEST cache separation.
    """
    return {
        "experiment_id": experiment_id,
        "candidate_id": candidate_id,
        "stage": stage,
        "fold_id": fold_id,
        "dataset_content_hash": dataset_content_hash,
        "factor_hash": factor_hash,
        "evaluation_config_hash": evaluation_config_hash,
        "portfolio_config_hash": portfolio_config_hash,
        "backtest_config_hash": backtest_config_hash,
        "walk_forward_config_hash": walk_forward_config_hash,
        "code_version": code_version,
        "environment_hash": environment_hash,
        "factor_engine_version": factor_engine_version,
        "evaluation_engine_version": evaluation_engine_version,
        "backtest_engine_version": backtest_engine_version,
        "validation_engine_version": validation_engine_version,
    }


def _new_trial_id() -> str:
    return f"trial_{uuid.uuid4().hex[:12]}"
