# Q-Research Demo Script (8-10 minutes)

## Timeline

### 0:00-0:45 — The Problem
> "Most financial AI agents can talk about stocks but can't actually research them. They generate trading strategies without validating correctness, can't detect data leakage, and produce results that can't be reproduced. Q-Research solves this by making LLMs propose while deterministic tools execute and verify."

**Show:** Q-Research README, four core principles.

### 0:45-1:30 — Architecture
> "The system has four layers: deterministic quant core for all calculations, research governance for experiments and critic review, a governed LangGraph agent with human approval gates, and presentation via FastAPI, Streamlit, and CLI."

**Show:** Architecture diagram, agent flow chart.

### 1:30-2:00 — Launch Demo
```bash
uv run qresearch demo init
uv run qresearch demo run --scenario healthy
```
> "We're running in Demo Mode — no API key, no internet, deterministic output using FakeLLM and synthetic data."

### 2:00-3:00 — Research Plan Approval
> "The agent generates a structured research plan and pauses. This is the first human approval gate. You can see the plan's objective, candidate budget, and data requirements. The plan is hashed — if the configuration changes, the hash changes, and the approval is invalidated."

**Show:** Plan Approval card in Streamlit, subject hash.

### 3:00-4:00 — Candidates and DSL Validation
> "The LLM proposes factor candidates in our canonical DSL. But here's the key — the LLM only proposes. The DSL validator checks syntax, whitelists operators, and scans for future data. If the LLM proposes `NEXT_CLOSE` or `shift(-1)`, those are rejected deterministically."

**Show:** DSL expression, candidate list, validation results.

### 4:00-5:00 — Train/Validation Results
> "Now the deterministic evaluation runs. All metrics — IC, RankIC, quantile returns, Sharpe — are computed by NumPy/SciPy functions, not the LLM. We see factor coverage, daily IC charts, and fold-level results."

**Show:** IC chart, quantile returns, fold summary table.

### 5:00-5:45 — PRE_TEST Critic
> "The PRE_TEST critic evaluates all non-test evidence. It checks for data quality issues, factor behavior, overfitting indicators, and stability across folds. If any blocking rule fails, the agent is stopped before Test access."

**Show:** PRE_TEST critic decision, rule matrix.

### 5:45-6:30 — Test Approval (Triple Gate)
> "Now the second human approval: Test access requires three conditions — frozen candidate selection, PRE_TEST critic = READY, and human approval. Any condition missing means TEST_ACCESS_BLOCKED."

**Show:** Test Approval card, triple gate status.

### 6:30-7:15 — FINAL Critic
> "After Test execution, the FINAL critic evaluates all evidence including Test metrics. Look at Train→Valid→Test degradation, sign flips, and cost sensitivity. The critic can PASS, PASS_WITH_WARNINGS, or REJECT."

**Show:** FINAL critic result, evidence per rule.

### 7:15-8:00 — Failure Memory and Audit
> "Every experiment is tracked. Failed experiments are categorized and stored. Before new research, the agent searches for similar past failures. The audit timeline shows every state transition and tool call."

**Show:** Audit timeline, failure memory categories.

### 8:00-8:45 — Reproduction and Summary
> "Every result is reproducible. The reproduction manifest records data hash, code hash, config hash, and random seed. Run the same command again — you get the same output."

**Summary:**
> "Q-Research demonstrates that LLMs can accelerate quant research without compromising correctness. The key design decisions: deterministic tools for all metrics, human approval gates for critical actions, structured failure memory for continuous improvement, and complete reproducibility for trust."

## Key Demos to Show

### 1. Healthy Case (5-min highlight)
Full research lifecycle completing successfully. Shows all gates working correctly.

### 2. Leakage Blocked (1-min quick demo)
```bash
uv run qresearch demo run --scenario leakage
```
LLM outputs `NEXT_CLOSE` → Leakage Scanner BLOCKS. No trial, no test, no fake performance.

### 3. Regime Shift Rejected (1-min quick demo)
```bash
uv run qresearch demo run --scenario regime-shift
```
Train good, Test fails → FINAL REJECT. Report still generated. No post-test re-selection.
