# AlphaCraft → Q-Research Migration Plan

## Modules to KEEP (with refactoring)

| Old Module | New Location | Notes |
|-----------|-------------|-------|
| `alphacraft/expression/parser.py` | `qresearch/factors/dsl/parser.py` | Rename functions to Q-Research conventions |
| `alphacraft/expression/nodes.py` | `qresearch/factors/dsl/ast.py` | Keep AST node types |
| `alphacraft/expression/analyzer.py` | `qresearch/factors/similarity.py` | Keep structural hashing |
| `alphacraft/expression/function_lib.py` | `qresearch/factors/dsl/grammar.py` | Keep operator registry |
| `alphacraft/evaluator.py` | `qresearch/factors/compute.py` | Core factor computation |
| `alphacraft/memory/zoo.py` | `qresearch/experiments/repository.py` | Factor registry + lifecycle |
| `alphacraft/data.py` | `qresearch/data/adapters/baostock_adapter.py` | Data loading |
| `alphacraft/llm/client.py` | `qresearch/llm/openai_compatible.py` | LLM provider |

## Modules to MOVE to tests/fixtures

| Old Module | New Location | Notes |
|-----------|-------------|-------|
| `alphacraft/data.py` (synthetic) | `tests/fixtures/synthetic_data.py` | Keep for CI/E2E |

## Modules to ARCHIVE (not used in Q-Research)

| Module | Reason |
|--------|--------|
| `alphacraft/foundry/` (GFN, GAN, crossover) | Deep learning not in MVP scope |
| `alphacraft/parliament/` | Multi-agent chat explicitly excluded |
| `alphacraft/benchmark.py` | Academic factor comparison — defer to Phase 2+ |
| `alphacraft/memory/crowding.py` | Defer to Phase 2+ |
| `alphacraft/memory/cross_market.py` | Defer to Phase 2+ |
| `alphacraft/memory/graph.py` | Defer to Phase 2+ |
| `alphacraft/memory/regime.py` | Defer to Phase 2+ |
| `alphacraft/render.py` | UI concern, not core |
| `alphacraft/pipeline.py` | Will be replaced by LangGraph orchestrator |
| `alphacraft/alpha_101.py` | Move to tests/fixtures |
| `alphacraft/engine/backtest.py` | Will be replaced by new SimpleDailyBacktest |
| `web/` | UI separate from core |

## New modules to BUILD

| Module | Purpose |
|--------|---------|
| `qresearch/evaluation/factor_metrics.py` | IC, RankIC, ICIR, decay, turnover |
| `qresearch/evaluation/leakage.py` | Future function detection |
| `qresearch/evaluation/stability.py` | Walk-forward, parameter sensitivity |
| `qresearch/backtest/simple_daily.py` | MVP daily backtest engine |
| `qresearch/data/quality.py` | Data quality checks |
| `qresearch/experiments/tracker.py` | Experiment lineage and comparison |
| `qresearch/experiments/memory.py` | Failure memory and retrieval |
| `qresearch/agents/` | LangGraph nodes (Phase 4) |
