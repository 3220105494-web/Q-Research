# Q-Research Progress

## Phase 0 + 0.5: Repository Skeleton & Engineering Acceptance ✅

**Phase 0 test count explanation:**
- Phase 0 baseline: 109 tests (80 legacy + 29 new characterization)
- Phase 0.5: 91 tests (6 legacy tests excluded via pytest addopts)
- Excluded tests: test_gfn_env.py, test_gfn_model.py, test_parliament.py (require torch/langchain), test_evaluator_char.py, test_data_char.py (require baostock network)
- Tests are excluded, NOT deleted. Recorded in pyproject.toml addopts and MIGRATION.md
- Phase 0.5 added 11 test functions across 4 test files (test_package: 2, test_cli: 3, test_config: 3, test_models: 9)

## Phase 1A: Deterministic Market Data Core ✅

**Implemented:**
- Canonical schema (24 columns with raw/adjusted prices, tradability, metadata)
- 4 data adapters: SyntheticDataAdapter, LocalCSVAdapter, LocalParquetAdapter, BaoStockAdapter
- Data normalization (empty string→null, type coercion, dedup, sort)
- Data quality checks (OHLC, volume, coverage, schema, primary key)
- Quality thresholds with blocking/error/warning/info severity
- DatasetManifest with content hashing
- Parquet storage with atomic write (temp→validate→move)
- DuckDB read-only query layer
- DataCatalog with adapter registry
- CLI: qresearch data ingest | validate | inspect | list
- Synthetic data marked as synthetic_test_only

**Directory structure:**
```
src/qresearch/data/
├── __init__.py, protocols.py, schemas.py, hashing.py
├── normalization.py, quality.py, manifest.py
├── storage.py, query.py, catalog.py, exceptions.py
└── adapters/ (synthetic, local_csv, local_parquet, baostock)
```

**Test results:** 115 passed (91 legacy + 24 new data tests)
- tests/unit/data/test_synthetic.py: 10 tests
- tests/unit/data/test_quality.py: 6 tests
- tests/unit/data/test_storage.py: 4 tests
- tests/unit/data/test_normalization.py: 4 tests

**CLI demo verified:**
```bash
qresearch data ingest --source synthetic --start 2023-01-01 --end 2023-06-30
→ cn_1d_synthetic_2023-01-01_2023-06-30_1687545a
  Rows: 2600, Instruments: 20, Dates: 130, Quality: PASS
```

**Engineering checks:** Ruff 0 errors, MyPy OK, 115 passed, CLI OK, build OK

**Known limitations:**
- BaoStock adapter requires network; tested with @pytest.mark.network
- 35 stocks x 484 days is Demo Universe only
- Synthetic data marked not_real_market_data=true

## Phase 1B: Factor DSL & Security (not started)
## Phase 2: Experiment System (not started)
## Phase 3: Agent Graph (not started)
## Phase 4: Critic & Reports (not started)
## Phase 5: API & UI (not started)
## Phase 6: Qlib Adapter (not started)
