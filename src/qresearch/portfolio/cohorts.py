"""Overlapping cohort scheduler — produces entry/exit dates per signal date."""
import hashlib

import pandas as pd

from qresearch.portfolio.calendar import TradingCalendar
from qresearch.portfolio.models import CohortRecord, PortfolioConfig


def build_cohorts(
    selected_df: pd.DataFrame,
    config: PortfolioConfig,
    calendar: TradingCalendar,
    factor_run_id: str,
    portfolio_config_hash: str,
) -> tuple[list[CohortRecord], pd.DataFrame]:
    """Generate cohort schedule from selected signal dates."""
    signal_dates = sorted(selected_df["datetime"].unique())
    records = []
    budget = config.cohort_budget

    for sd in signal_dates:
        entry_d = calendar.shift(pd.Timestamp(sd).date(), config.execution_lag_days)
        exit_d = calendar.shift(pd.Timestamp(sd).date(), config.execution_lag_days + config.holding_period_days)
        if entry_d is None or exit_d is None:
            continue

        day_data = selected_df[selected_df["datetime"] == sd]
        selected = day_data[day_data["selected"]]
        n = len(selected)
        if n == 0:
            continue

        cohort_id = _make_cohort_id(factor_run_id, portfolio_config_hash, str(sd), str(entry_d), str(exit_d))
        records.append(CohortRecord(
            cohort_id=cohort_id,
            signal_date=str(sd)[:10],
            planned_entry_date=str(entry_d),
            planned_exit_date=str(exit_d),
            selected_count=n,
            budget_fraction=budget,
        ))

    cohort_df = pd.DataFrame([r.model_dump() for r in records]) if records else pd.DataFrame()
    return records, cohort_df


def _make_cohort_id(fid: str, cfg_hash: str, sig: str, entry: str, exit_s: str) -> str:
    parts = f"{fid}|{cfg_hash}|{sig}|{entry}|{exit_s}"
    return hashlib.sha256(parts.encode()).hexdigest()[:16]
