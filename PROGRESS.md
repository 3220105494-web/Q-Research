# Q-Research Progress

## Phase 0: Repository Skeleton ✅

**Completed:**
- Git init with baseline commit (AlphaCraft baseline preserved)
- legacy/alphacraft branch created
- refactor/q-research branch created
- uv project configured (pyproject.toml)
- Base directory structure (src/qresearch/*)
- Domain models (ResearchRequest, FactorSpec, ExperimentSpec, CritiqueResult, etc.)
- Data schema (PriceFields with raw/adjusted/execution distinction)
- BacktestConfig, LabelConfig, DatasetManifest
- Characterization tests for legacy modules (Parser, Evaluator, FactorZoo, DataLoader)
- Structured logging (structlog)
- Minimal CLI (typer)
- Config files (app.yaml, critic_rules.yaml, backtest configs)
- README, ARCHITECTURE, PROGRESS
- .env.example

**Test results:** pending (run `uv run pytest`)

**Migration checklist:**
- [x] Git baseline
- [x] Legacy branch
- [x] Characterization tests
- [ ] Run all tests (80 existing + new characterization)
- [ ] CI configuration

**Next:** Phase 1 — Deterministic Quant Core (data quality checks, factor metrics, daily backtest engine, walk-forward)

## Phase 1: Deterministic Quant Core (not started)
## Phase 2: DSL & Security (not started)
## Phase 3: Experiment System (not started)
## Phase 4: Agent Graph (not started)
## Phase 5: Critic & Reports (not started)
## Phase 6: API & UI (not started)
## Phase 7: Qlib Adapter (not started)
