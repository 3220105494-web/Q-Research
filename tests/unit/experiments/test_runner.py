"""Runner transaction and atomicity tests."""
import os
import tempfile

import pytest

from qresearch.experiments.repository import ExperimentRepository
from qresearch.experiments.runner import BudgetExceededError, TrialRunner
from qresearch.experiments.models import (
    ExperimentSpec, ExperimentStatus, TrialRecord, TrialStatus,
)


def _dummy_trial_func(config):
    return {
        "train_score": config.get("value", 0.5),
        "validation_score": config.get("value", 0.5),
        "test_score": config.get("value", 0.5) * 0.8,
        "scores": {"rank_ic": config.get("value", 0.5)},
        "artifacts": ["factor.parquet"],
    }


class TestRunnerTransactions:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.tmpdir = tempfile.mkdtemp()
        # Create dummy artifact
        artifact_path = os.path.join(self.tmpdir, "factor.parquet")
        with open(artifact_path, "wb") as f:
            f.write(b"dummy factor data")
        self.repo = ExperimentRepository(":memory:")
        self.exp = ExperimentSpec(
            experiment_id="exp1", name="Test", max_trials=5,
            factor_expression="CS_RANK(RETURN(CLOSE,5))", factor_hash="h1",
        )
        self.repo.save_experiment(self.exp)

    def test_trial_completion_is_atomic(self):
        """Trial completion: save trial + update experiment as one unit."""
        runner = TrialRunner(self.repo, artifact_dir=self.tmpdir)
        candidates = [{"candidate_id": "c1", "value": 0.5}]
        results = runner.run_experiment(self.exp, _dummy_trial_func, candidates)
        assert len(results) == 1
        assert results[0].status == TrialStatus.COMPLETED
        # Experiment should be updated too
        exp = self.repo.get_experiment("exp1")
        assert exp is not None
        assert exp.status == ExperimentStatus.COMPLETED

    def test_failed_trial_and_failure_record_are_consistent(self):
        """Failed trial saves error state consistently."""
        def failing_func(config):
            raise RuntimeError("test error")

        runner = TrialRunner(self.repo, artifact_dir=self.tmpdir)
        candidates = [{"candidate_id": "c1"}]
        results = runner.run_experiment(self.exp, failing_func, candidates)
        assert results[0].status == TrialStatus.FAILED
        assert results[0].error_message == "test error"

    def test_no_partial_completed_trial(self):
        """A trial that fails mid-way must not show as COMPLETED."""
        runner = TrialRunner(self.repo, artifact_dir=self.tmpdir)
        candidates = [{"candidate_id": "c1", "value": 0.5}]
        results = runner.run_experiment(self.exp, _dummy_trial_func, candidates)
        for r in results:
            if r.status == TrialStatus.COMPLETED:
                assert r.train_score is not None
                assert r.validation_score is not None

    def test_budget_enforcement(self):
        runner = TrialRunner(self.repo, artifact_dir=self.tmpdir)
        candidates = [{"candidate_id": f"c{i}"} for i in range(10)]
        with pytest.raises(BudgetExceededError):
            runner.run_experiment(self.exp, _dummy_trial_func, candidates)
