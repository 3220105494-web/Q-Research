# Q-Research Reliability

## Determinism

All core golden tests produce identical output when run with the same seed, config, and input data. Only `created_at`, `runtime`, `request_id`, and temporary paths may vary.

## Fault Injection

Fault injection is gated by `QRESEARCH_FAULT_INJECTION=true`. Five categories:

| Category | Scenarios | Recovery |
|----------|-----------|----------|
| LLM | timeout, invalid_json, empty_response, leakage | Retry with backoff, budget enforcement |
| Process | 4 interrupt points | Checkpoint restore, no duplication |
| Artifact | missing, corrupted, wrong_size, schema_version | Cache blocked, failure recorded |
| Database | mid-transaction, partial_write, readonly | Rollback, no partial trial |
| Disk | tmp_write_fail, atomic_move_fail | Error handled, no corruption |

## Checkpoint Recovery

Interrupt at: plan_approval, train/val, pretest_critic, test_executor, report.
Resume verifies: no duplicate experiment, no duplicate trial, no duplicate test, approval preserved.

## Usage

```bash
qresearch reliability run --suite core
QRESEARCH_FAULT_INJECTION=true qresearch reliability run --suite fault-injection
```
