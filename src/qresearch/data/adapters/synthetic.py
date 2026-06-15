"""Synthetic data adapter — for testing and CI only.

All data is marked synthetic=True. Never use for production factor claims.
"""

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from qresearch.data.catalog import IngestRequest

logger = logging.getLogger(__name__)


@dataclass
class SyntheticConfig:
    n_instruments: int = 20
    base_price: float = 10.0
    daily_vol: float = 0.02
    seed: int = 42
    include_anomalies: bool = False
    anomaly_config: dict = field(default_factory=dict)


class SyntheticDataAdapter:
    source_name = "synthetic"

    def load_raw(self, request: IngestRequest) -> pd.DataFrame:
        cfg = SyntheticConfig(**request.synthetic_config) if request.synthetic_config else SyntheticConfig()
        rng = np.random.RandomState(cfg.seed)

        start = request.start or date(2023, 1, 1)
        end = request.end or date(2024, 12, 31)
        dates = pd.bdate_range(start, end)
        instruments = [f"SYNTH{i:04d}" for i in range(cfg.n_instruments)]

        rows = []
        for inst in instruments:
            price = cfg.base_price * (1 + rng.uniform(-0.5, 0.5))
            for dt_idx, dt in enumerate(dates):
                ret = rng.normal(0, cfg.daily_vol)
                price = price * (1 + ret)
                vol = max(0, rng.lognormal(15, 1))

                row = {
                    "instrument": inst,
                    "datetime": pd.Timestamp(dt),
                    "open_raw": price * (1 + rng.normal(0, 0.005)),
                    "high_raw": price * (1 + abs(rng.normal(0, 0.01))),
                    "low_raw": price * (1 - abs(rng.normal(0, 0.01))),
                    "close_raw": price,
                    "preclose_raw": price * (1 - ret),
                    "open_adj": price * (1 + rng.normal(0, 0.005)),
                    "high_adj": price * (1 + abs(rng.normal(0, 0.01))),
                    "low_adj": price * (1 - abs(rng.normal(0, 0.01))),
                    "close_adj": price,
                    "volume": vol,
                    "amount": price * vol,
                    "trade_status": "1",
                    "is_st": 0,
                    "tradable": True,
                }

                if cfg.include_anomalies and cfg.anomaly_config:
                    if cfg.anomaly_config.get("negative_price") and rng.random() < 0.01:
                        row["close_raw"] = -1
                    if cfg.anomaly_config.get("negative_volume") and rng.random() < 0.01:
                        row["volume"] = -vol
                    if cfg.anomaly_config.get("high_lt_low") and rng.random() < 0.01:
                        row["high_raw"], row["low_raw"] = row["low_raw"], row["high_raw"]
                    if cfg.anomaly_config.get("missing_price") and rng.random() < 0.02:
                        row["close_raw"] = np.nan
                    if cfg.anomaly_config.get("duplicate_keys") and dt_idx == 5:
                        rows.append(dict(row))
                    if cfg.anomaly_config.get("future_timestamp") and dt_idx == len(dates) - 1:
                        row["datetime"] = pd.Timestamp(end + timedelta(days=365))

                rows.append(row)

        df = pd.DataFrame(rows)
        df["source"] = "synthetic_test_only"
        df["source_adjustment"] = "raw"
        return df
