"""Benchmark tests."""
import pytest


class TestBenchmarkConfig:
    def test_benchmark_config_is_frozen(self):
        from qresearch.benchmark.models import BenchmarkConfig
        config = BenchmarkConfig(
            config_id="test-config",
            dataset_id="synthetic",
            start_date="2023-01-01",
            end_date="2023-12-31",
        )
        assert config.status == "DRAFT"
        config.freeze()
        assert config.status == "FROZEN"
        with pytest.raises(ValueError):
            config.freeze()  # Cannot freeze twice

    def test_baseline_direction_not_changed(self):
        from qresearch.benchmark.baselines import BASELINES
        assert BASELINES["reversal_5d"]["expected_direction"] == "positive"
        assert BASELINES["momentum_20d"]["expected_direction"] == "positive"
        assert BASELINES["volatility_20d"]["expected_direction"] == "positive"
        assert BASELINES["volume_price_corr_10d"]["expected_direction"] == "positive"

    def test_benchmark_id_is_stable(self):
        from qresearch.benchmark.models import BenchmarkConfig
        c1 = BenchmarkConfig(
            config_id="stable-test",
            dataset_id="synthetic",
            start_date="2023-01-01",
            end_date="2023-12-31",
        )
        c1.freeze()
        h1 = c1.config_hash()

        c2 = BenchmarkConfig(
            config_id="stable-test",
            dataset_id="synthetic",
            start_date="2023-01-01",
            end_date="2023-12-31",
        )
        c2.freeze()
        h2 = c2.config_hash()
        assert h1 == h2  # Same config → same hash

    def test_baselines_all_canonical_expressions(self):
        """All baseline expressions use canonical DSL."""
        from qresearch.benchmark.baselines import BASELINES
        for key, b in BASELINES.items():
            assert b["expression"]
            assert any(op in b["expression"] for op in ["CS_RANK", "RETURN", "TS_STD", "TS_CORR"])

    def test_ablation_does_not_disable_test_gate(self):
        from qresearch.benchmark.ablations import ABLATION_VARIANTS
        for variant_name, variant in ABLATION_VARIANTS.items():
            assert "test_gate" not in variant["disabled"], \
                f"{variant_name} must not disable test gate"
            if "test" in variant_name.lower() and "pretest" in variant_name.lower():
                assert "warning" in variant  # Ablation with pretest must warn
