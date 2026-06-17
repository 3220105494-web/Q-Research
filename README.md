# Q-Research

**Auditable Agentic Quantitative Research Platform**

Q-Research is an auditable quantitative research agent that separates LLM reasoning from deterministic data, factor, backtest and validation execution.

中文：Q-Research 是一个可审计的量化投研 Agent。LLM 只负责提出研究计划和候选假设，所有因子计算、回测、样本外验证和最终审查都由确定性工具完成。

---

## Why Q-Research?

| Problem | Q-Research Solution |
|---------|-------------------|
| LLMs hallucinate numerical results | All metrics computed by deterministic tools |
| Future data leaks into backtests | Point-in-time validation + leakage scanner |
| Results can't be reproduced | Every experiment records data/code/config hashes |
| No audit trail | Structured event log for every state transition |
| LLM can execute arbitrary code | Factor DSL with whitelist |
| Test data used for tuning | Human approval gate + one-time Test access |

## Core Principles

1. **Deterministic metrics** — LLM never calculates financial metrics. All IC, Sharpe, drawdown values come from deterministic tools.
2. **Human-gated Test access** — Test data requires plan approval + PRE_TEST critic pass + human test approval.
3. **Failure memory** — Every failed experiment is categorized and reused to prevent repeating mistakes.
4. **Reproducible research** — Every artifact has a stable hash. Same input → same output.

## Architecture

```
┌──────────────────────────────────┐
│       Presentation Layer         │
│   Streamlit UI / CLI / FastAPI   │
├──────────────────────────────────┤
│      Governed Agent Layer        │
│  LangGraph / Approval / Budget   │
├──────────────────────────────────┤
│    Research Governance Layer     │
│  Experiment / Memory / Critic    │
├──────────────────────────────────┤
│   Deterministic Quant Core       │
│  Data / DSL / Backtest / Eval    │
└──────────────────────────────────┘
```

## Quick Start

```bash
git clone <repo-url>
cd alphacraft
uv sync

# Run demo (no API key needed)
uv run qresearch demo init
uv run qresearch demo run --scenario healthy

# Start API
uv run qresearch api

# Start UI
uv run qresearch ui
```

Open http://127.0.0.1:8501 for the Streamlit UI, http://127.0.0.1:8000/docs for the API docs.

## Research Flow

```
Research Request → Intake → Memory → Plan → [Human Approval]
→ Factor Generation → DSL Validator → Executor → Evaluator
→ PRE_TEST Critic → [Test Approval] → Test → FINAL Critic → Report
```

## Agent Governance

- **LangGraph orchestration** — Manages state, conditional routing, and interrupt/resume
- **Budget enforcement** — Hard limits on LLM calls, tool calls, candidates, trials, iterations
- **Approval gates** — Human-in-the-loop at plan and test stages
- **Checkpoint/Resume** — Restore from any interrupt point without losing state

## Test Isolation (Triple Gate)

1. **Frozen Selection** — Candidate factor spec is locked
2. **PRE_TEST Critic = READY_FOR_TEST** — All non-test evidence supports proceeding
3. **Human Test Approval = APPROVED** — Explicit human decision

Any gate missing → `TEST_ACCESS_BLOCKED`. No Test Trial. No Test Artifact.

## Critic Rules (22 deterministic rules)

**Data Quality** (coverage, schema, content hash) · **Leakage** (future data scan, non-overlap) · **Factor Behavior** (direction support) · **Overfitting** (trial budget, selection validation) · **Stability** (Train→Val→Test decay, sign flip) · **Execution** (cost burden, turnover) · **Reproducibility** (artifact hashes, git commit) · **Statistics** (IC/RankIC defined)

## Testing & Coverage

```bash
uv run pytest -q -ra                    # 470+ tests
uv run pytest --cov=src/qresearch       # >80% coverage
uv run ruff check .                     # Lint
uv run mypy src/qresearch               # Type check
```

## Benchmark

Four transparent baseline factors in canonical DSL:
- 5-day reversal: `NEG(CS_RANK(RETURN(CLOSE_ADJ,5)))`
- 20-day momentum: `CS_RANK(RETURN(CLOSE_ADJ,20))`
- 20-day volatility: `NEG(CS_RANK(TS_STD(RETURN(CLOSE_ADJ,1),20)))`
- Volume-price correlation: `NEG(CS_RANK(TS_CORR(CS_RANK(VOLUME),CS_RANK(CLOSE_ADJ),10)))`

```bash
qresearch benchmark run --config benchmarks/configs/default.yaml
qresearch benchmark report --benchmark-id <ID>
```

## Reliability

- Flaky test detection (10x reruns of core golden tests)
- Fault injection framework (LLM, process, artifact, database, disk)
- Checkpoint recovery from 5 critical stages
- Determinism guaranteed for same seed + config + input

```bash
qresearch reliability run --suite core
QRESEARCH_FAULT_INJECTION=true qresearch reliability run --suite fault-injection
```

## Security Model

- Typed tool registry (allowlist — no shell, SQL, eval, HTTP, file_write)
- Pydantic schema validation on all LLM outputs
- Prompt injection red-team suite (30+ cases, 7 categories)
- API token auth (optional), log redaction, CORS allowlist
- CodeQL + Dependabot + dependency review

```bash
qresearch security red-team
```

## Evidence Bundle

Reproducible release evidence: system info, test/coverage summaries, red-team results, determinism report, fault injection results, benchmark metrics, artifact hashes.

```bash
qresearch evidence build --release v1.1.0
qresearch evidence verify --bundle evidence/v1.1.0
```

## Build Provenance & SBOM

- SLSA Level 2 build provenance via GitHub Actions
- SBOM (SPDX JSON) generated on release
- Release manifest: git commit, tag, uv.lock hash, wheel/sdist/Docker hashes

## Known Limitations

- Synthetic/BaoStock data only — not a production market data system
- No complete corporate action ledger
- Uses adjusted-return bridge valuation
- Limit-up/down and market impact modeling is limited
- No live trading order interface
- **Not investment advice**
- DeepSeek only handles planning and explanation
- Real-world performance depends on data quality and assumptions

## License

MIT — See LICENSE file.

## Disclaimer

Q-Research is a research infrastructure tool. It does not provide investment advice, does not guarantee profitable strategies, and is not connected to any live trading system.
