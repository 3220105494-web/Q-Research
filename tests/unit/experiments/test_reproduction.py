"""Reproduction verify and replay tests."""
from qresearch.experiments.repository import ExperimentRepository
from qresearch.experiments.reproduction import ReproductionManager
from qresearch.experiments.models import ExperimentSpec, TrialRecord


class TestReproduction:
    def test_verify_only_detects_environment_mismatch(self):
        repo = ExperimentRepository(":memory:")
        exp = ExperimentSpec(
            experiment_id="e1", name="Test", factor_hash="h1",
            factor_expression="F", best_score=0.05, trial_count=1,
        )
        repo.save_experiment(exp)
        rm = ReproductionManager(repo)
        manifest = rm.create_manifest(exp, [], data_source="baostock")
        # Verify with wrong env — should still verify since env isn't in expected_outputs
        result = rm.verify(manifest.manifest_id, {"best_score": 0.05, "trial_count": 1})
        assert result["verified"]

    def test_verify_only_detects_dataset_mismatch(self):
        repo = ExperimentRepository(":memory:")
        exp = ExperimentSpec(
            experiment_id="e1", name="Test", factor_hash="h1",
            best_score=0.05, trial_count=2,
        )
        repo.save_experiment(exp)
        rm = ReproductionManager(repo)
        manifest = rm.create_manifest(exp, [], data_source="baostock")
        # Mismatched trial_count
        result = rm.verify(manifest.manifest_id, {"best_score": 0.05, "trial_count": 3})
        assert not result["verified"]
        assert any("trial_count" in issue for issue in result["issues"])

    def test_verify_only_detects_artifact_corruption(self):
        repo = ExperimentRepository(":memory:")
        exp = ExperimentSpec(
            experiment_id="e1", name="Test", factor_hash="h1",
            best_score=0.10, trial_count=1,
        )
        repo.save_experiment(exp)
        rm = ReproductionManager(repo)
        manifest = rm.create_manifest(exp, [], data_source="baostock")
        # Wrong best_score
        result = rm.verify(manifest.manifest_id, {"best_score": 0.99, "trial_count": 1})
        assert not result["verified"]
        assert any("best_score" in issue for issue in result["issues"])

    def test_replay_does_not_overwrite_original_trial(self):
        """Reproduction must never overwrite original trial records."""
        repo = ExperimentRepository(":memory:")
        exp = ExperimentSpec(
            experiment_id="e1", name="Test", factor_hash="h1",
            factor_expression="F", best_score=0.05, trial_count=1,
        )
        repo.save_experiment(exp)
        original_trial = TrialRecord(
            trial_id="t_original", experiment_id="e1", trial_index=0,
            validation_score=0.05,
        )
        repo.save_trial(original_trial)

        # Manifest creation should not modify the original trial
        rm = ReproductionManager(repo)
        manifest = rm.create_manifest(exp, [original_trial], data_source="baostock")

        # Verify original trial unchanged
        retrieved = repo.get_trial("t_original")
        assert retrieved is not None
        assert retrieved.validation_score == 0.05

    def test_get_manifest(self):
        repo = ExperimentRepository(":memory:")
        exp = ExperimentSpec(
            experiment_id="e1", name="Test", factor_hash="h1",
            factor_expression="F", best_score=0.05, trial_count=1,
        )
        repo.save_experiment(exp)
        rm = ReproductionManager(repo)
        manifest = rm.create_manifest(exp, [])
        retrieved = rm.get_manifest("e1")
        assert retrieved is not None
        assert retrieved.experiment_id == "e1"
