# Q-Research Demo Bundle

Three pre-configured scenarios demonstrating the full research lifecycle.

## Prerequisites

- Python 3.11
- `uv sync` completed
- No API key required (uses FakeLLM + synthetic data)

## Quick Start

```bash
uv run qresearch demo init
uv run qresearch demo run --scenario healthy
```

## Scenarios

### 1. Healthy Research (`--scenario healthy`)
A-share 5-day short-term reversal factor. Completes full flow:
Plan Approval → Candidates → Train/Val → PRE_TEST → Test Approval → FINAL PASS → Report.

### 2. Leakage Blocked (`--scenario leakage`)
FakeLLM outputs a factor using future data (`NEXT_CLOSE`).
Expected: Leakage Scanner BLOCK. No Trial. No Test. No fake performance.

### 3. Regime Shift (`--scenario regime-shift`)
Factor performs well in Train/Validation but fails in Test.
Expected: FINAL Critic = REJECT. Report still generated. No post-test re-selection.

## Demo Constraints

- provider = fake (no API key)
- dataset = synthetic
- network = disabled
- 20-50 stocks, 1-2 years daily
- ≤3 candidates, ≤3 walk-forward folds
- Fixed seed 42
- Deterministic output
