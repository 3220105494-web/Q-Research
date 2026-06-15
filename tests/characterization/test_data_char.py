"""Characterization tests for legacy DataLoader.
"""

import pytest
from alphacraft.data import DataLoader, MarketData


class TestDataLoaderCharacterization:
    def test_load_returns_market_data(self):
        loader = DataLoader()
        data = loader.load_csi300("2023-01-01", "2024-12-31", n_stocks=35)
        assert isinstance(data, MarketData)
        assert len(data.stocks) >= 10
        assert len(data.dates) >= 100
        assert data.prices.shape == (len(data.dates), len(data.stocks))

    def test_load_is_deterministic(self):
        loader = DataLoader()
        d1 = loader.load_csi300("2023-01-01", "2024-12-31", n_stocks=35)
        d2 = loader.load_csi300("2023-01-01", "2024-12-31", n_stocks=35)
        assert d1.stocks == d2.stocks
        assert d1.dates == d2.dates

    def test_all_required_fields_present(self):
        loader = DataLoader()
        data = loader.load_csi300("2023-01-01", "2024-12-31", n_stocks=35)
        assert data.prices is not None
        assert data.opens is not None
        assert data.highs is not None
        assert data.lows is not None
        assert data.volumes is not None
        assert data.amounts is not None
        assert data.returns is not None
        assert data.market_caps is not None

    def test_returns_correctly_computed(self):
        """Forward returns should be approximately mean-reverting near zero."""
        import numpy as np
        loader = DataLoader()
        data = loader.load_csi300("2023-01-01", "2024-12-31", n_stocks=35)
        r = data.returns.values
        r_finite = r[~np.isnan(r) & ~np.isinf(r)]
        assert -0.05 < r_finite.mean() < 0.05
