# Changelog

## v1.0.0 (2026-06-16)

### Phase 1: Deterministic Core
- Synthetic and real (BaoStock) data adapters with canonical schema
- DuckDB-backed data query layer with Hive-partitioned Parquet storage
- Data quality validation (schema, OHLC, volume, coverage, composite)
- Factor DSL with recursive descent parser, immutable AST, and 22 operators
- Leakage scanner (forbidden fields, negative shift, centered rolling)
- Daily IC (Pearson + Spearman), quantile returns, turnover diagnostics
- Forward return label computation with execution lag
- SimpleDailyBacktestEngine with costs, sizing, execution, and valuation

### Phase 2: Experiment Memory
- DuckDB experiment repository with full CRUD and 9 tables
- Experiment lineage via NetworkX DAG with cycle detection
- Structural (hash) and numeric (correlation) factor deduplication
- Trial-level caching with artifact integrity verification
- Append-only audit event logger
- Reproduction manifest management
- Failure memory with fingerprint-based capture and merge

### Phase 3: Critic
- 22 deterministic critic rules across 8 categories
- PRE_TEST and FINAL evaluation modes with scope isolation
- EvidenceCollector with scope enforcement (Test forbidden in PRE_TEST)
- Rule-based decision engine (READY_FOR_TEST, BLOCKED, PASS, PASS_WITH_WARNINGS, REJECT)
- Markdown + HTML report rendering with stable hashing

### Phase 4: Governed Agent
- LangGraph orchestration adapter (StateGraph, interrupt, checkpoint)
- ResearchGraph domain state machine with 15 explicit stages
- BudgetTracker (LLM, tool, candidate, trial, iteration, retry limits)
- ApprovalGate with immutable subject hashing
- FakeLLMProvider (deterministic, configurable, no network) for CI
- DeepSeekProvider (OpenAI-compatible API with structured output)
- Typed ToolRegistry with allowlist enforcement

### Phase 5: Productization
- FastAPI application (13 endpoints: health, agents, approvals, experiments, critics, reports, artifacts)
- Streamlit UI (6 pages: Home, New Research, Agent Run, Experiments, Critic Report, Audit & Memory)
- CLI commands for api, ui, and demo execution
- Docker + docker-compose (qresearch-api + qresearch-ui services)
- Demo bundle with 3 scenarios (healthy, leakage, regime-shift)
- Release check script and demo scripts
- Comprehensive README, architecture docs, and interview guide
- 72 agent tests + 78 total new tests at 80%+ coverage
