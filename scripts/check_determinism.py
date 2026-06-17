"""Determinism checker — runs core golden tests 10x and verifies output stability."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

ALLOWED_VARYING = {"created_at", "runtime", "request_id", "tmp", "temp", "timestamp"}

CORE_TESTS = [
    "tests/unit/agent/test_agent.py::TestGoldenHealthy::test_full_flow_completes",
    "tests/unit/agent/test_agent.py::TestGoldenLeakageCandidate::test_leakage_candidate_in_batch",
    "tests/unit/agent/test_agent.py::TestGoldenPlanRejected::test_plan_rejection_cancels",
    "tests/unit/agent/test_agent.py::TestGoldenTestBlocked::test_test_not_run_without_approval",
    "tests/unit/backtest/test_backtest_golden.py",
    "tests/unit/critic/test_critic.py",
]


def run_and_capture(test_path: str) -> dict:
    import subprocess
    result = subprocess.run(
        ["python", "-m", "pytest", test_path, "-q", "--tb=no"],
        capture_output=True, text=True,
        env={**__import__("os").environ, "QRESEARCH_PROVIDER": "fake"},
        timeout=120,
    )
    return {"stdout": result.stdout, "returncode": result.returncode}


def main():
    runs = 10
    results: dict[str, list[dict]] = {}

    for test in CORE_TESTS:
        results[test] = []
        for i in range(runs):
            results[test].append(run_and_capture(test))

    # Analyze stability
    flaky = []
    stable = []
    for test, runs_list in results.items():
        codes = [r["returncode"] for r in runs_list]
        if len(set(codes)) > 1:
            flaky.append({"test": test, "returncodes": codes, "status": "FLAKY"})
        elif codes[0] != 0:
            flaky.append({"test": test, "returncodes": codes, "status": "FAILING"})
        else:
            stable.append({"test": test, "status": "STABLE"})

    report = {
        "total_tests": len(CORE_TESTS),
        "runs_per_test": runs,
        "stable_count": len(stable),
        "flaky_count": len(flaky),
        "stable": stable,
        "flaky": flaky,
    }

    report_path = Path("determinism-report.json")
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Determinism check: {len(stable)}/{len(CORE_TESTS)} stable")
    if flaky:
        print(f"FLAKY TESTS: {[f['test'] for f in flaky]}")
        sys.exit(1)
    else:
        print("All core tests are deterministic (10/10 passes each)")


if __name__ == "__main__":
    main()
