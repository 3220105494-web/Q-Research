"""Flaky test detector — reruns test suite N times and identifies unstable tests."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

RUNS = 10


def main():
    import subprocess

    test_paths = [
        "tests/unit/agent/",
        "tests/unit/backtest/",
        "tests/unit/critic/",
        "tests/unit/experiments/",
        "tests/unit/evaluation/",
        "tests/unit/factors/",
        "tests/unit/portfolio/",
        "tests/unit/validation/",
    ]

    all_results: dict[str, list[dict]] = {}

    for path in test_paths:
        test_name = path.split("/")[-2] if path.endswith("/") else path.split("/")[-1]
        all_results[test_name] = []
        for run_i in range(RUNS):
            start = time.time()
            result = subprocess.run(
                ["python", "-m", "pytest", path, "-q", "--tb=no"],
                capture_output=True, text=True,
                env={**__import__("os").environ, "QRESEARCH_PROVIDER": "fake"},
                timeout=300,
            )
            elapsed = time.time() - start
            all_results[test_name].append({
                "run": run_i + 1,
                "returncode": result.returncode,
                "duration_s": round(elapsed, 2),
                "output_tail": result.stdout.split("\n")[-3:] if result.stdout else [],
            })

    # Detect flaky tests
    flaky_modules = []
    stable_modules = []
    for module, runs in all_results.items():
        codes = [r["returncode"] for r in runs]
        pass_count = sum(1 for c in codes if c == 0)
        stable_count = len(set(codes))
        if stable_count > 1 or pass_count < RUNS:
            flaky_modules.append({
                "module": module,
                "pass_count": pass_count,
                "total_runs": RUNS,
                "returncodes": codes,
                "first_divergence": next((i for i, c in enumerate(codes) if c != codes[0]), -1),
            })
        else:
            stable_modules.append(module)

    report = {
        "runs": RUNS,
        "total_modules": len(test_paths),
        "stable_modules": len(stable_modules),
        "flaky_modules": len(flaky_modules),
        "stable": stable_modules,
        "flaky": flaky_modules,
    }

    report_path = Path("flaky-report.json")
    report_path.write_text(json.dumps(report, indent=2))

    print(f"Flaky check: {len(stable_modules)}/{len(test_paths)} modules stable across {RUNS} runs")
    if flaky_modules:
        for f in flaky_modules:
            print(f"  FLAKY: {f['module']} — {f['pass_count']}/{RUNS} passes")
        sys.exit(1)
    else:
        print("No flaky modules detected.")


if __name__ == "__main__":
    main()
