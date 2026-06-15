"""Market regime detection — classify current market conditions.

Regimes detected:
- Bull/Bear: based on price vs moving average
- HighVol/LowVol: based on realized volatility percentile
- Momentum/Reversal: based on cross-sectional momentum strength
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)

__all__ = ["RegimeDetector", "MarketRegime", "RegimeResult"]


class MarketRegime(str, Enum):
    BULL = "Bull"
    BEAR = "Bear"
    HIGH_VOL = "HighVol"
    LOW_VOL = "LowVol"
    MOMENTUM = "Momentum"
    REVERSAL = "Reversal"
    NEUTRAL = "Neutral"


@dataclass(frozen=True)
class RegimeResult:
    primary: MarketRegime
    secondary: list[MarketRegime]
    confidence: float  # 0-1
    details: dict


class RegimeDetector:
    """Detect market regime from price/return data."""

    def __init__(
        self,
        ma_window: int = 200,
        vol_percentile_high: float = 0.75,
        vol_percentile_low: float = 0.25,
        vol_window: int = 20,
        momentum_window: int = 60,
    ):
        self.ma_window = ma_window
        self.vol_percentile_high = vol_percentile_high
        self.vol_percentile_low = vol_percentile_low
        self.vol_window = vol_window
        self.momentum_window = momentum_window

        # Warm-up state
        self._vol_history: list[float] = []
        self._current_regime: Optional[RegimeResult] = None

    def update(self, prices: list[float]) -> RegimeResult:
        """Update regime classification from recent price data.

        Args:
            prices: list of daily closing prices (most recent last).
                    Must have at least ma_window observations.

        Returns:
            RegimeResult with primary and secondary regimes.
        """
        if len(prices) < self.ma_window:
            return RegimeResult(
                primary=MarketRegime.NEUTRAL,
                secondary=[],
                confidence=0.0,
                details={"reason": f"Need {self.ma_window} obs, got {len(prices)}"},
            )

        regimes: list[tuple[MarketRegime, float]] = []

        # Trend: Bull/Bear
        current = prices[-1]
        ma = sum(prices[-self.ma_window:]) / self.ma_window
        trend_score = (current - ma) / ma
        if trend_score > 0.05:
            regimes.append((MarketRegime.BULL, min(trend_score * 5, 1.0)))
        elif trend_score < -0.05:
            regimes.append((MarketRegime.BEAR, min(abs(trend_score) * 5, 1.0)))

        # Volatility
        if len(prices) >= self.vol_window:
            returns = [
                (prices[i] - prices[i - 1]) / prices[i - 1]
                for i in range(-self.vol_window, 0)
            ]
            vol = (sum(r ** 2 for r in returns) / len(returns)) ** 0.5
            self._vol_history.append(vol)

            if len(self._vol_history) > 100:
                self._vol_history = self._vol_history[-200:]

                sorted_vol = sorted(self._vol_history)
                high_thresh = sorted_vol[int(len(sorted_vol) * self.vol_percentile_high)]
                low_thresh = sorted_vol[int(len(sorted_vol) * self.vol_percentile_low)]

                if vol > high_thresh:
                    regimes.append((MarketRegime.HIGH_VOL, 0.8))
                elif vol < low_thresh:
                    regimes.append((MarketRegime.LOW_VOL, 0.8))

        # Momentum/Reversal
        if len(prices) >= self.momentum_window:
            ret = (prices[-1] - prices[-self.momentum_window]) / prices[-self.momentum_window]
            if ret > 0.10:
                regimes.append((MarketRegime.MOMENTUM, min(ret * 3, 1.0)))
            elif ret < -0.10:
                regimes.append((MarketRegime.REVERSAL, min(abs(ret) * 3, 1.0)))

        if not regimes:
            result = RegimeResult(
                primary=MarketRegime.NEUTRAL,
                secondary=[],
                confidence=0.3,
                details={"trend_score": trend_score},
            )
        else:
            regimes.sort(key=lambda x: x[1], reverse=True)
            result = RegimeResult(
                primary=regimes[0][0],
                secondary=[r[0] for r in regimes[1:3]],
                confidence=regimes[0][1],
                details={str(r[0]): conf for r, conf in regimes},
            )

        self._current_regime = result
        return result

    @property
    def current(self) -> Optional[RegimeResult]:
        return self._current_regime
