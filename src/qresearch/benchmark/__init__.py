"""Q-Research Benchmark — external evaluation harness with frozen configs."""
from qresearch.benchmark.baselines import BASELINES
from qresearch.benchmark.models import BenchmarkConfig, BenchmarkResult
from qresearch.benchmark.runner import run_benchmark
from qresearch.benchmark.metrics import compute_governance_metrics
from qresearch.benchmark.ablations import ABLATION_VARIANTS, run_ablation

__all__ = [
    "BASELINES", "BenchmarkConfig", "BenchmarkResult",
    "run_benchmark", "compute_governance_metrics",
    "ABLATION_VARIANTS", "run_ablation",
]
