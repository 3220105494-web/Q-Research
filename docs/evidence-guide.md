# Q-Research Evidence Bundle Guide

## Building

```bash
qresearch evidence build --release v1.1.0
```

Output: `evidence/v1.1.0/` containing 14 files with manifest.

## Verifying

```bash
qresearch evidence verify --bundle evidence/v1.1.0
```

Checks all files exist and content hashes match manifest.

## Contents

| File | Description |
|------|-------------|
| manifest.json | All files with hashes |
| system-info.json | Python, platform, release info |
| test-summary.json | Test count and results |
| coverage-summary.json | Coverage data |
| ci-summary.json | CI run info |
| security-summary.json | Security scan results |
| red-team-summary.json | Injection test results |
| determinism-summary.json | Flaky test report |
| fault-injection-summary.json | Fault test results |
| benchmark-summary.json | Benchmark metrics |
| ablation-summary.json | Ablation comparison |
| reproduction-summary.json | Repro instructions |
| artifact-hashes.json | All artifact hashes |
| README.md | Bundle documentation |

Evidence Bundles do NOT contain: API keys, user data, absolute paths, large market data, full prompts.
