# Q-Research Progress

## Phase 0: Repository Skeleton ✅

**Completed:**
- Git init with baseline commit (AlphaCraft preserved on legacy/alphacraft)
- refactor/q-research branch created
- uv project with Python 3.11.15
- Base directory structure (src/qresearch/*)
- Domain models (ResearchRequest, FactorSpec, ExperimentSpec, etc.)
- Data schema with raw/adjusted/execution price distinction
- Config models: CostConfig, PortfolioConfig, SelectionConfig, TradabilityConfig, LabelConfig
- Characterization tests for legacy modules
- Minimal CLI (typer)
- Config files (app.yaml, critic_rules.yaml, backtest configs)
- README, ARCHITECTURE, PROGRESS, MIGRATION, .env.example, .gitignore

**Test results:** 91 passed, 0 warnings
- 5 Q-Research unit tests (package, CLI, config, domain models)
- 80+ legacy AlphaCraft tests (preserved)
- 6 tests skipped (require optional deps: torch, langchain, baostock)

**Engineering checks:**
- Ruff: 0 errors ✅
- MyPy: 0 errors ✅  
- Pytest: 91 passed ✅
- uv lock --check: OK ✅
- qresearch --help: OK ✅
- uv build: OK ✅

**Commit:** fix(qresearch): complete phase 0 engineering acceptance

## Phase 0.5: Engineering Acceptance ✅

- Python 3.11.15 via uv
- uv.lock generated and verified
- pytest-timeout restored (thread mode for Windows)
- New unit tests: package, CLI, config, domain models
- Config semantics fixed (overlapping cohorts, cost split, tradability)
- LabelConfig unified with BacktestConfig time semantics
- Domain model coverage: CostConfig, PortfolioConfig, SelectionConfig, TradabilityConfig
- .env.example cleaned (no real-looking default keys)

## Phase 1: Deterministic Quant Core (not started)
## Phase 2: DSL & Security (not started)
## Phase 3: Experiment System (not started)
## Phase 4: Agent Graph (not started)
## Phase 5: Critic & Reports (not started)
## Phase 6: API & UI (not started)
## Phase 7: Qlib Adapter (not started)
