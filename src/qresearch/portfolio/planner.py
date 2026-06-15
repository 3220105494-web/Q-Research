"""Target weight planner — generates per-instrument-per-cohort weights."""
import hashlib
import pandas as pd

from qresearch.portfolio.models import PortfolioConfig, TargetWeight


def build_target_weights(
    selected_df: pd.DataFrame,
    cohorts: list,
    config: PortfolioConfig,
    factor_run_id: str,
    factor_hash: str,
    dataset_id: str,
    plan_id: str,
) -> pd.DataFrame:
    """Generate target weight plan from selected factors and cohort schedule."""
    rows = []
    budget = config.cohort_budget

    for cohort in cohorts:
        sd = cohort.signal_date
        day_data = selected_df[(selected_df["datetime"].astype(str).str[:10] == str(sd)[:10]) & (selected_df["selected"])]
        n = len(day_data)
        if n == 0:
            continue
        w = round(budget / n, 8)

        for _, row in day_data.iterrows():
            rows.append({
                "plan_id": plan_id,
                "cohort_id": cohort.cohort_id,
                "instrument": row["instrument"],
                "signal_datetime": str(row["datetime"])[:10],
                "planned_entry_datetime": cohort.planned_entry_date,
                "planned_exit_datetime": cohort.planned_exit_date,
                "factor_value": float(row["factor_value"]) if pd.notna(row.get("factor_value")) else None,
                "rank": int(row.get("rank", 0)),
                "target_weight": w,
                "status": "planned",
            })

    return pd.DataFrame(rows)


def make_plan_id(factor_run_id: str, portfolio_config_hash: str) -> str:
    return hashlib.sha256(f"{factor_run_id}|{portfolio_config_hash}".encode()).hexdigest()[:16]


def compute_ramp_up_exposure(plan_df: pd.DataFrame, config: PortfolioConfig) -> dict:
    """Compute planned exposure over time (ideal scenario, no execution failures)."""
    if len(plan_df) == 0:
        return {}
    dates = sorted(plan_df["planned_entry_datetime"].unique())
    h = config.holding_period_days
    target = config.gross_exposure_target

    exposures = []
    active_sets = []
    for d in dates:
        # Cohorts still active (entry <= d < exit in theoretical plan)
        active = plan_df[(plan_df["planned_entry_datetime"] <= d) & (plan_df["planned_exit_datetime"] > d)]
        active_count = active["cohort_id"].nunique()
        exp = min(active_count / h, 1.0) * target
        exposures.append({"date": d, "planned_exposure": round(exp, 4), "active_cohorts": active_count})
        active_sets.append(len(active))

    return {"max_exposure": target, "dates": exposures}
