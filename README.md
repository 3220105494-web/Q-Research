# AlphaCraft

**Multi-agent factor mining system with adversarial quality review.**

```
"Not just another factor miner — a Parliament that debates whether your alpha is real."

Mine → Debate → Evolve
```

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-42%20passed-brightgreen.svg)](./tests/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)

---

## What AlphaCraft Does

AlphaCraft combines **LLM-driven factor discovery** with **multi-agent adversarial debate** to find, validate, and lifecycle-manage quantitative alpha factors.

| Component | Role |
|-----------|------|
| **Factor Foundry** (3 routes) | Generate candidate alpha expressions |
| **Factor Parliament** (Bull vs Bear) | Debate factor quality in structured rounds |
| **Factor Zoo** (lifecycle tracker) | Register, deduplicate, and monitor factor health |
| **Knowledge Graph** (regime-aware) | Map factors to market states for adaptive selection |
| **Dashboard** (Streamlit) | Interactive terminal for the full pipeline |

### The Key Innovation

Existing projects fall into two camps:
- **Factor miners** (AlphaAgent, AlphaForge, RD-Agent) generate factors but never question them
- **Trading agents** (TradingAgents 70K★) debate stock picks but can't create new signals

**AlphaCraft is the first system that does both** — generating candidate factors AND subjecting them to structured adversarial review before they enter the production pool.

---

## Quick Start

```bash
# Install
cd alphacraft
pip install -e .

# CLI
alphacraft mine --direction "Short-term reversal with volume confirmation in CSI 300"
alphacraft debate --expression "rank(ts_delta(close, 20))"
alphacraft zoo list

# Dashboard
streamlit run web/app.py
```

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                     AlphaCraft Pipeline                   │
│                                                          │
│  ┌──────────────────┐   ┌─────────────────┐             │
│  │  Factor Foundry   │   │ Factor Parliament │            │
│  │                  │   │                 │             │
│  │  Route A: LLM ───┼──▶│  Bull Bench     │            │
│  │  Route B: GFN ───┤   │  Bear Bench     │──▶ Verdict │
│  │  Route C: GAN ───┘   │  Speaker        │             │
│  │       │            │                 │             │
│  │  Crossover ◀───────▶│                 │             │
│  └───────┬──────────┘   └────────┬────────┘             │
│          │                       │                       │
│  ┌───────▼───────────────────────▼────────┐             │
│  │            Factor Zoo                   │             │
│  │  Register • Dedup • Lifecycle • Crowding│             │
│  └───────┬────────────────────────────────┘             │
│          │                                               │
│  ┌───────▼────────┐  ┌──────────────┐                  │
│  │ Knowledge Graph │  │ Cross-Market  │                  │
│  │ Regime → Factor │  │ A股 → S&P 500 │                  │
│  └────────────────┘  └──────────────┘                  │
└──────────────────────────────────────────────────────────┘
```

### Expression Language

AlphaCraft uses a Lisp-style function-call syntax with **50+ operators** spanning:

| Category | Examples |
|----------|---------|
| Time-series | `ts_mean`, `ts_slope`, `ts_beta`, `ts_ema`, `ts_zscore` |
| Cross-sectional | `rank`, `zscore`, `group_demean`, `neutralize` |
| Technical | `rsi`, `macd`, `bband` |
| Robust | `winsorize`, `ts_quantile` |
| Path-dependent | `ts_drawdown`, `ts_argmax` |

Example expression:
```
rank(winsorize(group_demean(ts_zscore(div(sub(close, ts_mean(close, 20)), ts_std(close, 20)), 252), industry), 0.01, 0.99))
```

### Factor Parliament Debate

Each factor undergoes structured debate across 5 dimensions:

| Round | Topic | Bull Argues | Bear Challenges |
|-------|-------|-------------|-----------------|
| 1 | Statistical Validity | IC > 0.03, IR > 0.4 | p-hacking, multiple testing |
| 2 | Economic Rationale | Behavioral/risk-premium theory | Spurious correlation |
| 3 | Incremental Value | Low correlation with existing | Redundant with known factors |
| 4 | Robustness | Consistent across sub-periods | Regime-dependent |
| 5 | Practicality | Reasonable turnover, capacity | Transaction costs, crowding |

### Factor Lifecycle

```
BIRTH ──▶ GROWTH ──▶ MATURITY ──▶ DECLINE ──▶ DEAD
  │         │           │            │           │
  New       IC > 0.02   Stable       IC < 0.015  Retired
            verified     production   warning     auto-evict
```

---

## Project Structure

```
alphacraft/
├── src/alphacraft/
│   ├── expression/       # Factor AST, parser, 50+ function library
│   ├── foundry/          # LLM + GFlowNet + GAN routes + crossover
│   │   ├── gfn_route/    # GFlowNet for diversity-driven exploration
│   │   └── gan_route/    # GAN for adversarial factor generation
│   ├── parliament/       # Bull/Bear/Speaker debate system
│   ├── memory/           # FactorZoo, KnowledgeGraph, Regime, Crowding
│   ├── engine/           # Backtest engine (IS/OOS split)
│   ├── llm/              # LLM client with retry
│   └── cli.py            # CLI: mine, debate, zoo
├── web/                  # Streamlit dashboard
│   ├── app.py            # 4-panel terminal UI
│   └── assets/style.css  # Dark quant theme
├── tests/                # 42 tests, 0 warnings
├── config/default.yaml   # Hydra configuration
└── README.md
```

---

## Design Principles

1. **Quant-correct dedup**: Structural hashing preserves variable names and parameters — `ts_mean(close, 20)` ≠ `ts_mean(volume, 20)`, unlike AST-topology-only approaches
2. **IS/OOS split**: Every factor is evaluated on separate train/validation periods. Parliament sees both.
3. **Neutralization enforced**: FactorAgent prompts require `winsorize` + `group_demean` on every expression
4. **EMA-tracked lifecycle**: 20-observation minimum before lifecycle transitions, with EMA-weighted IC and volatility checks
5. **3-route crossover**: LLM (economic intuition) ↔ GFN (diversity) ↔ GAN (throughput) exchange top factors every N rounds

---

## Quant Credibility

- **Function catalog** includes regression operators (`ts_slope`, `ts_beta`, `ts_residual`), group operators (`group_demean`, `group_zscore`), robust statistics (`winsorize`, `neutralize`), and path-dependent operators (`ts_drawdown`, `ts_argmax`)
- **Chinese A-share awareness**: `adj_factor` (复权因子), `limit_up`/`limit_down`, `suspension`, `industry` variables
- **Transaction cost model**: Configurable stamp duty (印花税 0.05%), commission, slippage
- **Multiple testing**: Bonferroni/FDR correction aware — EvalAgent threshold set at |IC| > 0.03, not 0.02
- **Spanning test**: Topology-similar factors in zoo flag redundancy before Parliament convenes

---

## CLI Reference

```bash
# Mine factors from a research direction
alphacraft mine -d "Low volatility anomaly with quality filter" -n 5 -k 3

# Debate a specific factor expression
alphacraft debate -e "rank(ts_zscore(close, 252))" -r 3

# Inspect the factor zoo
alphacraft zoo list
alphacraft zoo info <factor_id>
alphacraft zoo stats
```

---

## Built With

- **LangGraph** — agent orchestration
- **PyParsing** — expression grammar
- **PyTorch** — GFlowNet + GAN neural models
- **NetworkX** — factor knowledge graph
- **Plotly** — interactive visualizations
- **Streamlit** — dashboard
- **Qlib** (optional) — real market data backtesting

---

## License

MIT License. See [LICENSE](./LICENSE) for details.

---

*AlphaCraft is research software. It provides tools for factor discovery and analysis. All trading decisions remain the responsibility of the user.*
