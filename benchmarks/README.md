# Q-Research Benchmark Suite

## Configs
- `default.yaml` — Frozen synthetic benchmark (no network required)
- `bao_stock.yaml` — Optional real-data benchmark (requires network + baostock)

## Baselines
Four transparent factor baselines in canonical DSL:
1. 5-day reversal: `NEG(CS_RANK(RETURN(CLOSE_ADJ,5)))`
2. 20-day momentum: `CS_RANK(RETURN(CLOSE_ADJ,20))`
3. 20-day volatility: `NEG(CS_RANK(TS_STD(RETURN(CLOSE_ADJ,1),20)))`
4. Volume-price correlation: `NEG(CS_RANK(TS_CORR(CS_RANK(VOLUME),CS_RANK(CLOSE_ADJ),10)))`

## Anti-Cheating Rules
- Config is FROZEN — no post-test modification
- Test results cannot influence candidate selection
- Failed results must be preserved
- All folds reported, not just best fold

## Usage
```bash
qresearch benchmark run --config benchmarks/configs/default.yaml
qresearch benchmark show --benchmark-id <ID>
qresearch benchmark compare --left <ID> --right <ID>
qresearch benchmark report --benchmark-id <ID>
```

## Disclaimer
Real-data benchmark results are research diagnostics, not investment advice.
