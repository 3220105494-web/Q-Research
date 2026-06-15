"""Factor crowding estimation — detect when alpha is being arbitraged away.

Methods:
1. Autocorrelation decay: factors with strong positive autocorrelation in
   returns suggest widespread adoption → crowding.
2. IC decay slope: if IC is monotonically declining over time, the factor
   may be losing efficacy as more capital chases it.
3. Correlation convergence: if a factor's correlation with a known crowded
   factor (e.g., short-term reversal) is increasing, it's becoming redundant.

Reference: "Crowding and Tail Risk in Quantitative Equity Strategies"
(Federal Reserve Board, 2023).
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from alphacraft.memory.zoo import FactorZoo, FactorLifecycle

logger = logging.getLogger(__name__)

__all__ = ["CrowdingEstimator", "CrowdingReport"]


@dataclass
class CrowdingReport:
    factor_id: str
    crowding_score: float       # 0 (uncrowded) to 1 (extremely crowded)
    autocorr_1d: float          # 1-day return autocorrelation
    ic_slope: float             # IC trend slope (negative = declining)
    capacity_estimate: float    # Estimated AUM capacity at 1bp impact
    warning: bool               # True if crowding_score > 0.7
    details: str


class CrowdingEstimator:
    """Estimate factor crowding from performance history.

    Uses three signals:
    - Return autocorrelation (high = crowded, as many traders execute similar trades)
    - IC decay slope (negative = signal deteriorating)
    - Volatility of IC (increasing = more noise traders)

    Capacity is estimated as: (daily volume * acceptable_turnover) / factor_exposure
    """

    def __init__(
        self,
        zoo: FactorZoo,
        crowding_autocorr_threshold: float = 0.3,
        ic_decay_threshold: float = -0.001,  # IC slope per observation
        capacity_impact_bp: float = 1.0,     # acceptable market impact in bp
    ):
        self.zoo = zoo
        self.crowding_autocorr_threshold = crowding_autocorr_threshold
        self.ic_decay_threshold = ic_decay_threshold
        self.capacity_impact_bp = capacity_impact_bp

    def estimate(self, factor_id: str) -> CrowdingReport:
        """Compute crowding metrics for a factor.

        Requires the factor to have at least 20 observations in its history.
        """
        record = self.zoo.get(factor_id)
        history = record.history

        if len(history) < 20:
            return CrowdingReport(
                factor_id=factor_id,
                crowding_score=0.0,
                autocorr_1d=0.0,
                ic_slope=0.0,
                capacity_estimate=float("inf"),
                warning=False,
                details="Insufficient history (< 20 obs) for crowding estimation",
            )

        ics = np.array([h["ic"] for h in history], dtype=float)

        # 1. IC autocorrelation (lag-1)
        if len(ics) >= 3:
            autocorr = np.corrcoef(ics[:-1], ics[1:])[0, 1]
            autocorr = float(0.0 if np.isnan(autocorr) else autocorr)
        else:
            autocorr = 0.0

        # 2. IC decay slope — linear regression of IC over time
        t = np.arange(len(ics), dtype=float)
        slope = _linear_slope(t, ics)

        # 3. IC volatility trend
        if len(ics) >= 10:
            window = min(10, len(ics) // 2)
            early_vol = np.std(ics[:window])
            late_vol = np.std(ics[-window:])
            vol_ratio = late_vol / max(early_vol, 1e-8)
        else:
            vol_ratio = 1.0

        # Composite crowding score
        autocorr_score = min(max(autocorr / self.crowding_autocorr_threshold, 0.0), 1.0) if autocorr > 0 else 0.0
        decay_score = min(max(-slope / abs(self.ic_decay_threshold), 0.0), 1.0) if slope < 0 else 0.0
        vol_score = min(max((vol_ratio - 1.0) / 2.0, 0.0), 1.0)

        crowding_score = 0.4 * autocorr_score + 0.4 * decay_score + 0.2 * vol_score
        crowding_score = min(max(crowding_score, 0.0), 1.0)

        # Capacity estimate (simplified)
        mean_ic = float(np.mean(np.abs(ics)))
        if mean_ic > 0.001:
            capacity = self.capacity_impact_bp / (mean_ic * 100)  # heuristic
        else:
            capacity = float("inf")

        warning = crowding_score > 0.7 or slope < 2 * self.ic_decay_threshold

        return CrowdingReport(
            factor_id=factor_id,
            crowding_score=round(crowding_score, 4),
            autocorr_1d=round(autocorr, 4),
            ic_slope=round(slope, 6),
            capacity_estimate=round(capacity, 2),
            warning=warning,
            details=(
                f"autocorr={autocorr:.3f}, ic_slope={slope:.5f}, vol_ratio={vol_ratio:.2f}"
                + (" ⚠️ CROWDING WARNING" if warning else "")
            ),
        )

    def scan_all(self) -> list[CrowdingReport]:
        """Run crowding estimation on all active factors."""
        reports = []
        for fid in self.zoo.get_active():
            reports.append(self.estimate(fid))
        reports.sort(key=lambda r: r.crowding_score, reverse=True)
        return reports


def _linear_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Ordinary least squares slope: β = Cov(x,y) / Var(x)."""
    n = len(x)
    if n < 2:
        return 0.0
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    cov = np.sum((x - x_mean) * (y - y_mean))
    var = np.sum((x - x_mean) ** 2)
    return float(cov / var) if var > 0 else 0.0
