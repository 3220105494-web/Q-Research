"""Benchmark report generation — JSON, Markdown, HTML."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def generate_json_report(benchmark_result: Any, output_dir: str = "reports") -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"benchmark-{benchmark_result.benchmark_id}.json"
    path.write_text(json.dumps(benchmark_result.model_dump(), indent=2, default=str))
    return path


def generate_markdown_report(benchmark_result: Any, baselines: dict, ablated: dict | None = None) -> str:
    lines = [
        "# Q-Research Benchmark Report",
        f"**Benchmark ID:** {benchmark_result.benchmark_id}",
        f"**Config:** {benchmark_result.config_id}",
        f"**Generated:** {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Baselines",
        "| Factor | Expression | Direction | Window |",
        "|--------|-----------|-----------|--------|",
    ]
    for key, b in baselines.items():
        lines.append(f"| {b['name']} | `{b['expression']}` | {b['expected_direction']} | {b['largest_window']} |")

    lines += [
        "",
        "## Governance Metrics",
        "```json",
        json.dumps(benchmark_result.governance_metrics, indent=2),
        "```",
        "",
        "## Notes",
        "- Real-data results are research diagnostics, not investment advice.",
        "- Config is frozen -- no post-test tuning.",
    ]
    return "\n".join(lines)
