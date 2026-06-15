"""Decay curve — IC at multiple holding periods."""
import numpy as np
import pandas as pd

from qresearch.evaluation.labels import compute_labels, compute_label_hash
from qresearch.evaluation.models import ForwardLabelConfig, DecayConfig
from qresearch.evaluation.alignment import align
from qresearch.evaluation.daily_ic import compute_daily_ic, summarize_ic


def compute_decay(
    factor_df: pd.DataFrame,
    dataset_id: str,
    dataset_hash: str,
    config: DecayConfig | None = None,
) -> pd.DataFrame:
    """Compute IC decay across holding periods."""
    cfg = config or DecayConfig()
    rows = []
    for h in cfg.holding_periods:
        lc = ForwardLabelConfig(holding_period_days=h)
        labels = compute_labels(dataset_id, lc)
        merged = align(factor_df, labels)
        daily = compute_daily_ic(merged, min_assets=10)
        pearson_s = summarize_ic(daily, "pearson_ic")
        rank_s = summarize_ic(daily, "rank_ic")
        rows.append({
            "holding_period_days": h,
            "label_coverage": round(float(labels["label_valid"].mean()), 4),
            "valid_date_count": pearson_s.get("valid_date_count", 0),
            "mean_ic": pearson_s.get("mean"),
            "mean_rank_ic": rank_s.get("mean"),
            "icir": pearson_s.get("icir_annualized"),
        })
    return pd.DataFrame(rows)
