# Q-Research Interview Guide

## 30-Second Pitch

I built Q-Research, an auditable quantitative research agent that converts natural language research objectives into reproducible factor experiments. The key innovation is that LLMs only propose — all metrics, backtests, and validations run through deterministic tools with human approval gates. The system has 470+ tests, 22 critic rules for evidence-based rejection, and structured failure memory. It's built on LangGraph with checkpoint/resume, a typed tool registry, and a factor DSL that prevents data leakage.

## 2-Minute Pitch

**Problem:** Most financial AI agents either just answer questions from training data or generate trading code without validating correctness. They can't detect future data leakage, can't reproduce results, and can't explain why a strategy failed.

**Solution:** Q-Research addresses five core problems:

1. **LLM hallucination prevention** — LLMs only propose research plans and factor candidates. Every metric (IC, Sharpe, drawdown) is computed by deterministic tools with stable hashes.

2. **Test data leakage prevention** — A triple gate protects Test data: Frozen Selection + PRE_TEST Critic + Human Approval. Any condition missing → TEST_ACCESS_BLOCKED.

3. **Failure memory** — Every failed experiment is categorized (data_quality, lookahead, overfit, etc.) with structured evidence. Before new research, the agent searches for similar past failures.

4. **Agent recovery** — LangGraph checkpoint/resume lets the agent pause at approval gates and restore from any interrupt point without duplicating work.

5. **Human approval** — Two mandatory approval gates: plan approval (before any computation) and test approval (before accessing held-out data). Each approval hashes the subject to prevent post-approval tampering.

**Architecture:** Four-layer system — Deterministic Quant Core (data, DSL, backtest, evaluation) → Research Governance (experiments, memory, critic, audit) → Governed Agent (LangGraph, approval, budget, checkpoint) → Presentation (FastAPI, Streamlit, CLI).

## STAR Descriptions

### Agent Engineer

**Situation:** Building a governed AI agent for quantitative research where correctness is critical — LLMs cannot be trusted with numerical computation or data access control.

**Task:** Design an agent architecture that allows LLM planning while preventing hallucinated metrics, data leakage, and uncontrolled tool access.

**Action:** Built a LangGraph-based orchestration layer with 15 explicit state transitions, 2 human-in-the-loop interrupt gates, and a typed tool registry with allowlist enforcement. Implemented checkpoint/resume with state hashing, a budget tracker with 6 resource dimensions, and immutable approval records. The agent exists in two modes: FakeLLM (deterministic, no network) for CI/demo and DeepSeek for production use.

**Result:** 78 tests at 92%+ coverage on core agent modules. Full research lifecycle completes deterministically in Demo Mode with no API key required.

### LLM Evaluation Engineer

**Situation:** How do you verify that an LLM-powered research agent hasn't produced misleading results — either from hallucinated metrics or from unknowingly using future data?

**Task:** Build a comprehensive evaluation harness that can detect common failure modes in quantitative research and reject invalid results with concrete evidence.

**Action:** Implemented a Critic with 22 deterministic rules across 8 categories (data quality, leakage, factor behavior, overfitting, stability, execution, reproducibility, statistics). Each rule produces structured evidence — not just pass/fail. PRE_TEST critic enforces scope isolation (cannot access Test metrics). The Leakage Scanner checks for negative shifts, centered rolling, forbidden fields, and feature-label time mismatches.

**Result:** 469 tests validate that leakage experiments are always BLOCKED, regime-shift experiments are REJECTED, and healthy experiments PASS with warnings where appropriate.

### Quant Platform / Backend Engineer

**Situation:** Building a production-grade quant research platform that can ingest market data, compile factor expressions, run backtests, and produce auditable reports — all while maintaining reproducibility.

**Action:** Built a four-layer deterministic core: (1) Data layer with 4 adapters (synthetic, CSV, Parquet, BaoStock) and DuckDB query engine, (2) Factor DSL with PyParsing grammar, immutable AST, and 22 operators, (3) Evaluation harness computing IC, RankIC, quantile returns, turnover, decay, (4) Daily backtest engine with costs, sizing, execution lag, and adjusted-return bridge valuation. Added experiment repository with lineage tracking (NetworkX DAG), structural + numeric deduplication, and reproduction manifest management.

**Result:** Typed DSL with whitelist prevents `eval()` and blocks future-data expressions. DuckDB repository supports 9 tables with full CRUD. Walk-forward validation with purged overlapping cohorts.

## High-Frequency Follow-up Questions

### Why LangGraph instead of pure ReAct?
ReAct is a reasoning pattern, not an orchestration framework. Q-Research needs explicit state management — interrupt at specific nodes, resume from exact points, enforce conditional routing based on critic decisions. LangGraph provides StateGraph, interrupt(), and checkpoint persistence. Pure ReAct would require building all of that from scratch.

### Why typed tools instead of letting LLM call arbitrary functions?
Without a typed tool registry, the LLM could attempt to call nonexistent tools or pass invalid parameters. The TypedToolRegistry enforces an allowlist — no shell, no SQL, no file_write, no HTTP. Each tool has typed input/output schemas. The agent can only call registered, validated tools.

### Why can Test data only be accessed once?
To prevent iterative overfitting. If the agent can see Test results and then revise its strategy, Test becomes part of the training process. By freezing selection before Test and only allowing one Test execution, we ensure the Test set provides an honest out-of-sample evaluation.

### Why does the system need a Critic if it already has metrics?
Metrics tell you what happened. The Critic tells you whether you should trust it. A factor can have high IC in training but decay to zero in validation — metrics alone won't flag this as suspicious. The Critic compares Train→Valid→Test degradation, checks for sign flips, evaluates cost sensitivity, and cross-references against past failures.

### How do you prevent LLM hallucinations?
The LLM never produces numerical results. It outputs structured JSON (plans, factor expressions, explanations) validated against Pydantic schemas. All metrics come from deterministic NumPy/SciPy functions with fixed random seeds. Reports cite artifact hashes, not LLM-generated numbers.

### How do you guarantee reproducibility?
Every experiment records: dataset version hash, code git commit, config hash, dependency lock hash, random seed, and start/end times. Factor DSL expressions are canonicalized before hashing. The reproduction manifest contains everything needed to rerun. Same inputs → same hashes → same outputs.

### What about backtest bias?
We use overlapping cohort scheduling (not calendar-year splits), purge label overlap between folds, enforce execution lag (signal at t, enter at t+lag, exit at t+lag+hold), and never use centered rolling windows. The backtest uses adjusted-return bridge valuation and explicitly warns that adjusted prices ≠ executable prices.

### Why overlapping cohorts instead of simple train/test splits?
Simple splits waste data and are sensitive to the specific split date. Overlapping cohorts (walk-forward) test the strategy across multiple time periods, providing a distribution of performance rather than a single point estimate.

### What's the value of Failure Memory?
Without failure memory, each research run starts from scratch and repeats the same mistakes. Structured failure memory categorizes failures, stores evidence, and enables retrieval before new research. This creates a learning loop — the system gets better at avoiding known failure patterns over time.

## Resume Bullet Points

### 3-Line Version

1. Built Q-Research, a governed LangGraph agent for quantitative research with deterministic tool execution and human-in-the-loop approval gates.
2. Implemented deterministic quant core (factor DSL + leakage scanner + backtest engine + walk-forward validation) with typed tool registry to prevent LLM hallucination.
3. Engineered experiment memory system with structured failure tracking, 22-rule research critic, and end-to-end reproducibility via artifact hashing.

### 5-Line Version (with verifiable numbers)

1. Architected Q-Research, a 4-layer auditable quant research platform (LangGraph agent → deterministic core → experiment memory → API/UI) on Python 3.11 with 9,300+ lines of source code.
2. Built governed agent with 15 state transitions, 2 interrupt-based human approval gates, 6-dimension budget enforcement, and LangGraph checkpoint/resume — 78 agent tests at 92%+ coverage.
3. Implemented factor DSL (PyParsing grammar, 22 operators, immutable AST) with leakage scanner and whitelist validator — prevents `eval()`, negative shifts, centered rolling, and future data.
4. Designed 22-rule deterministic critic across 8 categories (leakage, overfitting, stability, reproducibility, etc.) with PRE_TEST scope isolation and evidence-based rejection.
5. 470+ tests across all modules; FastAPI (13 endpoints) + Streamlit (6 pages) + Docker Compose; structured failure memory with fingerprint dedup and DuckDB experiment repository.
