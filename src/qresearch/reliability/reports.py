"""Fault injection report generator."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qresearch.reliability.models import FaultInjectionResult


def generate_report(results: list[FaultInjectionResult], output_dir: str = "reports") -> Path:
    """Generate a JSON fault injection report."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    passed = sum(1 for r in results if r.passed)
    failed = sum(1 for r in results if not r.passed)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_scenarios": len(results),
        "passed": passed,
        "failed": failed,
        "results": [r.model_dump() for r in results],
    }

    report_path = output / f"fault-injection-report-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}.json"
    report_path.write_text(json.dumps(report, indent=2))
    return report_path
