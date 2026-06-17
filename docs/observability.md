# Q-Research Observability

## Overview

OpenTelemetry-based tracing, metrics, and structured logging. **Disabled by default** (`QRESEARCH_OBSERVABILITY_ENABLED=false`).

## Traces

Spans: agent.run, agent.node, llm.request, tool.call, experiment.run, trial.run, factor.evaluate, backtest.run, walk_forward.run, critic.run, report.generate, approval.wait.

Context: agent_run_id, experiment_id, trial_id, tool_call_id, critic_id, provider, model, status, error_code.

## Metrics

| Metric | Description |
|--------|-------------|
| agent_runs_total | Total agent runs |
| agent_blocked_total | Runs blocked by budget/critic |
| llm_calls_total | LLM API calls |
| llm_failures_total | Failed LLM calls |
| tool_calls_total | Deterministic tool calls |
| trials_total | Experiment trials |
| trial_cache_hits_total | Cache hits |
| critic_decisions_total | Critic evaluations |
| test_access_blocked_total | Test gate blocks |
| artifact_integrity_failures_total | Hash mismatches |

## Redaction

API keys, Authorization headers, absolute paths, and full prompts are stripped from all telemetry. Verified by `test_telemetry_redacts_api_key`.
