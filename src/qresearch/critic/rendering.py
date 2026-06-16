"""Report rendering — Markdown and HTML output from ReportModel."""
import html as _html
from typing import Any

from qresearch.critic.models import ReportModel


def render_markdown(report: ReportModel) -> str:
    """Render ReportModel as Markdown."""
    lines = []
    lines.append("# Q-Research Critic Report")
    lines.append("")
    lines.append(f"**Critic ID:** `{report.critic_id}`")
    lines.append(f"**Experiment:** `{report.experiment_id}`")
    lines.append(f"**Mode:** {report.mode}")
    lines.append(f"**Decision:** **{report.decision}**")
    lines.append(f"**Generated:** {report.generated_at}")
    lines.append("")

    # Executive Summary
    lines.append("## 1. Executive Summary")
    lines.append("")
    lines.append(report.executive_summary)
    lines.append("")

    # Hypothesis
    lines.append("## 2. Research Hypothesis")
    lines.append("")
    lines.append(report.hypothesis)
    lines.append("")

    # Factor Definition
    lines.append("## 3. Factor Definition")
    lines.append("")
    lines.append(f"```\n{report.factor_definition}\n```")
    lines.append("")

    # Data Quality
    lines.append("## 4. Data Quality")
    lines.append("")
    _render_rule_table(lines, report.data_quality)

    # Leakage
    lines.append("## 5. Leakage and Time Semantics")
    lines.append("")
    _render_rule_table(lines, report.leakage_rules)

    # Stability
    lines.append("## 6. Stability Diagnostics")
    lines.append("")
    _render_rule_table(lines, report.stability_diagnostics)

    # Reproducibility
    lines.append("## 7. Reproducibility")
    lines.append("")
    _render_rule_table(lines, report.reproducibility)

    # Rule Matrix
    lines.append("## 8. Critic Rule Matrix")
    lines.append("")
    _render_full_rule_matrix(lines, report.rule_matrix)

    # Final Decision
    lines.append("## 9. Final Decision")
    lines.append("")
    lines.append(f"**{report.final_decision}**")
    lines.append("")

    # Limitations
    lines.append("## 10. Known Limitations")
    lines.append("")
    for lim in report.known_limitations:
        lines.append(f"- {lim}")
    lines.append("")

    # Disclaimer
    lines.append("---")
    lines.append("")
    lines.append(report.disclaimer)
    lines.append("")
    lines.append(report.disclaimer_cn)
    lines.append("")

    return "\n".join(lines)


def render_html(report: ReportModel) -> str:
    """Render ReportModel as single-file static HTML. Escapes all user input."""
    md_content = render_markdown(report)
    # Simple conversion: wrap in HTML, escape content, use <pre> for simplicity
    # In production, use a proper markdown-to-HTML converter
    escaped = _html.escape(md_content)

    html_str = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Q-Research Critic Report — {_html.escape(report.critic_id)}</title>
    <style>
        body {{ font-family: 'Segoe UI', system-ui, sans-serif; max-width: 900px; margin: 0 auto; padding: 2rem; background: #181818; color: #e0e0e0; }}
        h1, h2 {{ color: #64b5f6; }}
        pre {{ background: #2d2d2d; padding: 1rem; border-radius: 4px; overflow-x: auto; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th, td {{ padding: 0.5rem 1rem; text-align: left; border-bottom: 1px solid #444; }}
        th {{ background: #333; }}
        .PASS {{ color: #81c784; }}
        .FAIL, .BLOCKING {{ color: #e57373; }}
        .WARN {{ color: #ffb74d; }}
        .INCONCLUSIVE {{ color: #90a4ae; }}
        .decision {{ font-size: 1.2em; font-weight: bold; padding: 0.5em; border-radius: 4px; }}
        .BLOCKED, .REJECT {{ background: #4a2020; }}
        .READY_FOR_TEST, .PASS {{ background: #1b3a1b; }}
        .PASS_WITH_WARNINGS {{ background: #3a3510; }}
        .INCONCLUSIVE {{ background: #2a2a2a; }}
    </style>
</head>
<body>
    <pre>{escaped}</pre>
    <footer style="margin-top:2rem;padding-top:1rem;border-top:1px solid #444;color:#888;">
        {_html.escape(report.disclaimer)}
    </footer>
</body>
</html>"""
    return html_str


def _render_rule_table(lines: list[str], rules: list[dict[str, Any]]) -> None:
    if not rules:
        lines.append("_No rules evaluated in this category._")
        lines.append("")
        return
    lines.append("| Rule | Status | Severity | Message |")
    lines.append("|------|--------|----------|---------|")
    for r in rules:
        status = r.get("status", "N/A")
        lines.append(f"| `{r.get('rule_code', '?')}` | {status} | {r.get('severity', '?')} | {r.get('message', '')} |")
    lines.append("")


def _render_full_rule_matrix(lines: list[str], rules: list[dict[str, Any]]) -> None:
    if not rules:
        lines.append("_No rules evaluated._")
        lines.append("")
        return
    lines.append("| Rule Code | Category | Status | Severity | Observed | Threshold | Message |")
    lines.append("|-----------|----------|--------|----------|----------|-----------|---------|")
    for r in rules:
        lines.append(
            f"| `{r.get('rule_code', '?')}` | {r.get('category', '?')} | {r.get('status', '?')} | "
            f"{r.get('severity', '?')} | {r.get('observed', '?')} | {r.get('threshold', '?')} | "
            f"{r.get('message', '')[:80]} |"
        )
    lines.append("")
