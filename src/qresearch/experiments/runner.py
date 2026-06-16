"""Trial runner — executes trials with budget enforcement."""
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from qresearch.experiments.cache import TrialCache
from qresearch.experiments.hashing import trial_input_hash
from qresearch.experiments.models import (
    ExperimentSpec,
    ExperimentStatus,
    TrialRecord,
    TrialStatus,
)
from qresearch.experiments.repository import ExperimentRepository

TrialFunc = Callable[[dict[str, Any]], dict[str, Any]]


class BudgetExceededError(Exception):
    """Raised when the trial budget is exceeded."""


class TrialRunner:
    """Executes trials for an experiment with budget enforcement and caching."""

    def __init__(self, repo: ExperimentRepository, artifact_dir: str | None = None):
        self.repo = repo
        self.cache = TrialCache(repo, artifact_dir=artifact_dir)

    def run_experiment(
        self,
        experiment: ExperimentSpec,
        trial_func: TrialFunc,
        candidates: list[dict[str, Any]],
        data_hash: str = "",
        config_snapshot: dict[str, Any] | None = None,
    ) -> list[TrialRecord]:
        """Run all trials for an experiment.

        Args:
            experiment: The experiment specification.
            trial_func: Function that takes a config dict and returns a results dict.
            candidates: List of candidate configs to evaluate.
            data_hash: Hash of the data snapshot for cache key.
            config_snapshot: Full config for reproducibility.

        Returns:
            List of completed TrialRecords.

        Raises:
            BudgetExceededError: If trials would exceed max_trials.
        """
        if len(candidates) > experiment.max_trials:
            raise BudgetExceededError(
                f"Candidates ({len(candidates)}) exceed max_trials ({experiment.max_trials})"
            )

        config = config_snapshot or {}
        results: list[TrialRecord] = []

        for i, candidate in enumerate(candidates):
            candidate_id = candidate.get("candidate_id", f"cand_{i}")
            factor_expression = candidate.get("factor_expression", experiment.factor_expression)
            trial_config = {**config, **candidate}

            # Compute input hash for cache lookup
            ihash = trial_input_hash(
                experiment.experiment_id, i, factor_expression, data_hash, trial_config
            )

            # Check cache
            cached = self.cache.lookup(ihash)
            if cached is not None:
                cached_trial = self.cache.create_cached_trial(
                    experiment.experiment_id, i, ihash, cached
                )
                self.repo.save_trial(cached_trial)
                results.append(cached_trial)
                continue

            # Execute trial
            trial = self._execute_trial(
                experiment.experiment_id, i, candidate_id,
                factor_expression, ihash, trial_config, trial_func,
            )
            results.append(trial)

        # Update experiment stats
        if results:
            best = max(results, key=lambda t: t.validation_score or float("-inf"))
            experiment.best_trial_id = best.trial_id
            experiment.best_score = best.validation_score
            experiment.trial_count = len(results)
            experiment.status = ExperimentStatus.COMPLETED
            self.repo.save_experiment(experiment)

        return results

    def _execute_trial(
        self,
        experiment_id: str,
        trial_index: int,
        candidate_id: str,
        factor_expression: str,
        input_hash: str,
        trial_config: dict[str, Any],
        trial_func: TrialFunc,
    ) -> TrialRecord:
        trial = TrialRecord(
            trial_id=_new_trial_id(),
            experiment_id=experiment_id,
            trial_index=trial_index,
            status=TrialStatus.RUNNING,
            input_hash=input_hash,
            config_snapshot=trial_config,
            candidate_id=candidate_id,
            started_at=datetime.now(UTC).isoformat(),
        )
        self.repo.save_trial(trial)

        try:
            result = trial_func(trial_config)
            trial.train_score = result.get("train_score")
            trial.validation_score = result.get("validation_score")
            trial.test_score = result.get("test_score")
            trial.scores = result.get("scores", {})
            trial.artifacts = result.get("artifacts", [])
            trial.status = TrialStatus.COMPLETED
        except Exception as e:
            trial.status = TrialStatus.FAILED
            trial.error_message = str(e)
            trial.error_traceback = _get_traceback()

        trial.completed_at = datetime.now(UTC).isoformat()
        if trial.started_at:
            try:
                start_dt = datetime.fromisoformat(trial.started_at)
                end_dt = datetime.fromisoformat(trial.completed_at)
                trial.duration_seconds = (end_dt - start_dt).total_seconds()
            except (ValueError, TypeError):
                pass

        self.repo.save_trial(trial)
        return trial


def _new_trial_id() -> str:
    return f"trial_{uuid.uuid4().hex[:12]}"


def _get_traceback() -> str:
    import io
    import traceback
    buf = io.StringIO()
    traceback.print_exc(file=buf)
    return buf.getvalue()
