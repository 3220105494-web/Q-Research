# Q-Research Architecture

## Design Principles

1. **Correctness first.** All numerical outputs from deterministic tools, never LLM.
2. **Reproducible.** Every experiment records data, code, config, and environment hashes.
3. **Secure.** Factor DSL with whitelist; sandbox execution for arbitrary code.
4. **Auditable.** Structured event log for every state transition and tool call.

## System Layers

```
Web UI / CLI
    │
FastAPI Service
    │
LangGraph Orchestrator (intake → plan → approve → generate → validate → execute → evaluate → critic → report)
    │
├── LLM Adapter (planning, generation, explanation)
└── Deterministic Tools (data, DSL, backtest, risk, report)
    │
Data & Experiment Storage (DuckDB + Parquet + SQLite)
```

## Key Modules

| Module | Responsibility |
|--------|---------------|
| `factors/dsl/` | Parse, validate, compile factor expressions |
| `evaluation/` | Compute IC, RankIC, ICIR, turnover, decay |
| `backtest/` | Daily Top-K long-short with costs and filters |
| `data/` | Ingest, validate, query market data |
| `experiments/` | Record and compare experiments |
| `llm/` | Structured LLM output with Pydantic validation |

## Data Model

Price fields distinguish raw, adjusted, and execution prices:
- Factor computation uses adjusted prices
- Backtest execution uses actual tradable prices
- Point-in-time available_at field prevents lookahead bias

## Time Semantics

t-day close → compute factor → t+1 open execution → hold h days → evaluate
