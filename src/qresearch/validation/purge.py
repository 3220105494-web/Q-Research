"""Label-overlap purge — ensures labels don't cross split boundaries."""
import pandas as pd

from qresearch.portfolio.calendar import TradingCalendar
from qresearch.validation.models import FoldRange, PurgeReport


def purge_labels(df: pd.DataFrame, fold: FoldRange, field: str, lag: int, hold: int, cal: TradingCalendar) -> PurgeReport:
    """Remove rows whose label exits after the split boundary."""
    original = len(df)
    if field not in df.columns:
        return PurgeReport(split_name="train", original_rows=original, retained_rows=original, purged_rows=0)

    # For train: signal on D_start, exit <= train_end → signal <= train_end - lag - hold
    df_dt = df["datetime"].values
    max_signal = cal.shift(fold.train_end, -(lag + hold))
    max_val = cal.shift(fold.validation_end, -(lag + hold))

    # Keep rows where entry+exit stay within the period
    def _safe(dt, end_date):
        entry = cal.shift(dt, lag)
        exit_d = cal.shift(dt, lag + hold)
        return entry is not None and exit_d is not None and exit_d <= end_date

    train_mask = [_safe(pd.Timestamp(d).date(), fold.train_end) for d in df_dt]
    retained = df[train_mask]
    purged = original - len(retained)

    return PurgeReport(
        split_name="train", original_rows=original,
        retained_rows=len(retained), purged_rows=purged,
        reason_codes=["LABEL_CROSSES_BOUNDARY"] if purged > 0 else [],
    )
