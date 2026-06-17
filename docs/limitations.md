# Known Limitations

## Data

- **Synthetic data** is for demonstration only — no real market microstructure
- **BaoStock data** provides daily OHLCV only — no tick-level, no Level 2, no order book
- **No complete corporate action ledger** — dividends, splits, and rights issues are handled via adjusted prices only, which may introduce approximation errors
- **No point-in-time database** for financial statements — fundamental data availability dates are approximated

## Backtest

- **Adjusted-return bridge valuation** — uses adjusted close prices to compute returns, which do not correspond to actual executable prices
- **Limit-up/down modeling is limited** — Chinese A-share ±10% limit is checked but fill assumptions at limit prices are optimistic
- **Market impact is not modeled** — assumes infinite liquidity at the execution price
- **Single-currency** — no multi-currency portfolio support

## Execution

- **No live trading interface** — this is a research tool, not an execution platform
- **No broker API integration** — cannot connect to brokerage accounts
- **No order management system** — no order splitting, no TWAP/VWAP execution algorithms

## Agent

- **LLM providers** — DeepSeek is supported for planning and explanation only; no other providers are tested
- **FakeLLM** produces deterministic but canned responses — useful for testing but not representative of real LLM behavior
- **No multi-agent debate** — the agent is a single governed pipeline, not a multi-role chat system

## General

- **Not investment advice** — Q-Research is a research infrastructure tool; all output is for research purposes only
- **Real-world performance depends on data quality and assumptions** — backtest results do not guarantee future performance
- **Windows/Linux only** — tested on Windows 11 and Ubuntu; macOS not tested
- **Single-machine** — designed for single-machine deployment (RTX 4060, 16-32GB RAM); no distributed computing support
