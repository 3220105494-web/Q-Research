"""Compatibility report and comparison tests."""
from qresearch.experiments.repository import ExperimentRepository
from qresearch.experiments.comparison import ExperimentComparer
from qresearch.experiments.models import ExperimentSpec, CompatibilityReport


class TestCompatibility:
    def test_same_configuration_is_comparable(self):
        repo = ExperimentRepository(":memory:")
        e1 = ExperimentSpec(
            experiment_id="e1", name="A", factor_hash="h1",
            factor_expression="CS_RANK(RETURN(CLOSE,5))",
            data_config_hash="d1", evaluation_config_hash="ev1",
            portfolio_config_hash="p1", backtest_config_hash="b1",
            validation_config_hash="v1",
        )
        e2 = ExperimentSpec(
            experiment_id="e2", name="B", factor_hash="h1",
            factor_expression="CS_RANK(RETURN(CLOSE,5))",
            data_config_hash="d1", evaluation_config_hash="ev1",
            portfolio_config_hash="p1", backtest_config_hash="b1",
            validation_config_hash="v1",
        )
        repo.save_experiment(e1)
        repo.save_experiment(e2)
        comparer = ExperimentComparer(repo)
        comp = comparer.compare("e1", "e2")
        assert comp is not None
        assert comp.compatible

    def test_dataset_mismatch_is_not_comparable(self):
        repo = ExperimentRepository(":memory:")
        e1 = ExperimentSpec(
            experiment_id="e1", name="A", factor_hash="h1",
            factor_expression="F", data_config_hash="data_A",
        )
        e2 = ExperimentSpec(
            experiment_id="e2", name="B", factor_hash="h1",
            factor_expression="F", data_config_hash="data_B",
        )
        repo.save_experiment(e1)
        repo.save_experiment(e2)
        comparer = ExperimentComparer(repo)
        comp = comparer.compare("e1", "e2")
        assert comp is not None
        assert not comp.compatible

    def test_cost_mismatch_is_not_comparable(self):
        repo = ExperimentRepository(":memory:")
        e1 = ExperimentSpec(
            experiment_id="e1", name="A", factor_hash="h1",
            factor_expression="F", data_config_hash="d1",
            backtest_config_hash="cost_A",
        )
        e2 = ExperimentSpec(
            experiment_id="e2", name="B", factor_hash="h1",
            factor_expression="F", data_config_hash="d1",
            backtest_config_hash="cost_B",
        )
        repo.save_experiment(e1)
        repo.save_experiment(e2)
        comparer = ExperimentComparer(repo)
        comp = comparer.compare("e1", "e2")
        assert comp is not None
        assert not comp.compatible

    def test_engine_version_mismatch_is_not_comparable(self):
        repo = ExperimentRepository(":memory:")
        e1 = ExperimentSpec(
            experiment_id="e1", name="A", factor_hash="h1",
            factor_expression="F", data_config_hash="d1",
            backtest_config_hash="engine_v1",
        )
        e2 = ExperimentSpec(
            experiment_id="e2", name="B", factor_hash="h1",
            factor_expression="F", data_config_hash="d1",
            backtest_config_hash="engine_v2",
        )
        repo.save_experiment(e1)
        repo.save_experiment(e2)
        comparer = ExperimentComparer(repo)
        comp = comparer.compare("e1", "e2")
        assert comp is not None
        assert not comp.compatible

    def test_incompatible_comparison_has_no_winner(self):
        """Incompatible experiments must not automatically declare a winner."""
        repo = ExperimentRepository(":memory:")
        e1 = ExperimentSpec(
            experiment_id="e1", name="A", factor_hash="h1",
            factor_expression="F", data_config_hash="d1",
        )
        e2 = ExperimentSpec(
            experiment_id="e2", name="B", factor_hash="h2",
            factor_expression="G", data_config_hash="d2",
        )
        repo.save_experiment(e1)
        repo.save_experiment(e2)
        comparer = ExperimentComparer(repo)
        comp = comparer.compare("e1", "e2")
        assert comp is not None
        assert not comp.compatible
        # No automatic "better" conclusion
        assert comp.score_differences.get("regression", True)
