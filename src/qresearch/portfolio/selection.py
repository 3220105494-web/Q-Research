"""Top-K selection — long-only, cross-sectional per date."""
import math

import pandas as pd

from qresearch.portfolio.models import PortfolioConfig, TiePolicy


def select_topk(
    ranked_df: pd.DataFrame,
    config: PortfolioConfig,
) -> pd.DataFrame:
    """Select top-K stocks per signal date. Ties handled per config."""
    result = ranked_df.copy()
    result["selected"] = False

    for dt, grp in result.groupby("datetime"):
        eligible = grp[grp["eligible"]]
        n = len(eligible)
        if n == 0:
            continue

        if config.selection_mode == "percentage":
            k = max(1, math.ceil(n * (config.top_k_pct or 0.20)))
        else:
            k = min(config.top_k or 10, n)

        # Sort by rank (which is ascending for negative, descending for positive)
        if config.expected_direction == "negative":
            sorted_grp = eligible.sort_values("rank", ascending=True)
        else:
            sorted_grp = eligible.sort_values("rank", ascending=True)

        if config.tie_policy == TiePolicy.INCLUDE_ALL_AT_CUTOFF:
            cutoff_rank = sorted_grp.iloc[:k]["rank"].max()
            selected = sorted_grp[sorted_grp["rank"] <= cutoff_rank]
        else:
            selected = sorted_grp.iloc[:k]

        result.loc[selected.index, "selected"] = True

    return result
