"""Forward label computation — t-day signal → t+1+exec_lag entry → t+1+exec_lag+h exit.

Default: t close signal → t+1 open entry → t+6 open exit (holding=5, lag=1).
"""

import hashlib

import numpy as np
import pandas as pd

from qresearch.data.query import MarketDataQueryService
from qresearch.evaluation.models import ForwardLabelConfig, LabelInvalidReason

LABEL_DEFINITION_VERSION = "1"


def compute_labels(
    dataset_id: str,
    config: ForwardLabelConfig | None = None,
    query_service: MarketDataQueryService | None = None,
) -> pd.DataFrame:
    """Generate forward return labels for each signal date and instrument."""
    cfg = config or ForwardLabelConfig()
    qs = query_service or MarketDataQueryService()

    cols = ["instrument", "datetime", cfg.entry_price_field, cfg.exit_price_field]
    df = qs.load(dataset_id, columns=cols)
    df = df.sort_values(["instrument", "datetime"]).reset_index(drop=True)

    entry_col = cfg.entry_price_field
    exit_col = cfg.exit_price_field
    lag = cfg.execution_lag_days
    hold = cfg.holding_period_days

    result = df[["instrument", "datetime"]].copy()
    groups = df.groupby("instrument")

    entry_prices = groups[entry_col].shift(-lag)
    exit_prices = groups[exit_col].shift(-(lag + hold))

    result["entry_price"] = entry_prices
    result["exit_price"] = exit_prices
    result["entry_datetime"] = groups["datetime"].shift(-lag)
    result["exit_datetime"] = groups["datetime"].shift(-(lag + hold))

    fwd_ret = exit_prices / np.maximum(entry_prices, 1e-8) - 1
    result["forward_return"] = fwd_ret
    result["label_valid"] = True
    result["invalid_reason"] = None

    # Mark invalid labels
    mask_missing_entry = entry_prices.isna()
    mask_missing_exit = exit_prices.isna()
    mask_neg_entry = (entry_prices <= 0) if cfg.require_positive_prices else pd.Series(False, index=df.index)
    mask_neg_exit = (exit_prices <= 0) if cfg.require_positive_prices else pd.Series(False, index=df.index)

    result.loc[mask_missing_entry, "label_valid"] = False
    result.loc[mask_missing_entry, "invalid_reason"] = LabelInvalidReason.MISSING_ENTRY_PRICE.value
    result.loc[mask_missing_exit & ~mask_missing_entry, "label_valid"] = False
    result.loc[mask_missing_exit & ~mask_missing_entry, "invalid_reason"] = LabelInvalidReason.MISSING_EXIT_PRICE.value
    result.loc[mask_neg_entry & result["label_valid"], "label_valid"] = False
    result.loc[mask_neg_entry & (result["invalid_reason"].isna()), "invalid_reason"] = LabelInvalidReason.NON_POSITIVE_ENTRY_PRICE.value
    result.loc[mask_neg_exit & result["label_valid"], "label_valid"] = False
    result.loc[mask_neg_exit & (result["invalid_reason"].isna()), "invalid_reason"] = LabelInvalidReason.NON_POSITIVE_EXIT_PRICE.value

    return result


def compute_label_hash(config: ForwardLabelConfig, dataset_content_hash: str) -> str:
    """Stable hash based on config and dataset."""
    parts = f"{LABEL_DEFINITION_VERSION}|{config.model_dump_json()}|{dataset_content_hash}"
    return hashlib.sha256(parts.encode()).hexdigest()[:16]
