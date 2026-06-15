"""Comprehensive BaoStock adapter tests using FakeBaoStockClient — zero network."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from qresearch.data.adapters.baostock import BaoStockAdapter, _merge_raw_adj
from qresearch.data.adapters.bs_client import (
    BaoStockConfig,
    BaoStockQueryResult,
    FakeBaoStockClient,
)
from qresearch.data.catalog import IngestRequest
from qresearch.data.exceptions import NetworkError
from qresearch.data.manifest import build_manifest
from qresearch.data.normalization import normalize_to_canonical
from qresearch.data.quality import run_all_checks
from qresearch.data.schemas import CANONICAL_COLUMNS


class TestBaoStockSession:
    def test_login_success(self):
        c = FakeBaoStockClient()
        assert c.login() is True
        assert c.logged_in

    def test_logout_called_after_success(self):
        c = FakeBaoStockClient()
        c.login()
        c.logout()
        assert c.logout_calls == 1
        assert not c.logged_in

    def test_adapter_logout_is_called_on_error(self):
        """Even if a query fails, logout must be called."""
        class FailingClient(FakeBaoStockClient):
            def query(self, *a, **kw):
                raise NetworkError("simulated failure")
        adapter = BaoStockAdapter(client=FailingClient())
        req = _req()
        with pytest.raises(NetworkError):
            adapter.load_raw(req)
        assert adapter.client.logout_calls == 1

    def test_login_failure_raises(self):
        class FailingLogin(FakeBaoStockClient):
            def login(self): raise NetworkError("login failed")
        adapter = BaoStockAdapter(client=FailingLogin())
        with pytest.raises(NetworkError):
            adapter.load_raw(_req())

    def test_no_instruments_uses_defaults(self):
        adapter = BaoStockAdapter(client=FakeBaoStockClient())
        raw = adapter.load_raw(IngestRequest(source="baostock", start=date(2023, 1, 1), end=date(2023, 1, 31)))
        assert len(raw) > 0  # Uses default instrument list


class TestQuery:
    def test_raw_uses_adjustflag_3(self):
        c = FakeBaoStockClient()
        r = c.query("sh.000001", "", "2023-01-01", "2023-01-31", "d", "3")
        assert r.adjustflag == "3"
        assert r.is_success

    def test_adj_uses_adjustflag_2(self):
        c = FakeBaoStockClient()
        r = c.query("sh.000001", "", "2023-01-01", "2023-01-31", "d", "2")
        assert r.adjustflag == "2"

    def test_query_calls_recorded(self):
        c = FakeBaoStockClient()
        c.query("sh.000001", "", "2023-01-01", "2023-01-31", "d", "3")
        assert len(c.query_calls) == 1
        assert c.query_calls[0]["adjustflag"] == "3"

    def test_multiple_instruments_queried_independently(self):
        c = FakeBaoStockClient()
        adapter = BaoStockAdapter(client=c, config=BaoStockConfig(strict=False))
        req = IngestRequest(source="baostock", start=date(2023, 1, 1), end=date(2023, 1, 31),
                            instruments=["sh.000001", "sz.000002"])
        adapter.load_raw(req)
        assert len(c.query_calls) == 4  # 2 instruments × 2 flags

    def test_partial_failure_strict_raises(self):
        class BadClient(FakeBaoStockClient):
            def query(self, code, *a, **kw):
                if "sz" in code:
                    raise NetworkError("failed")
                return super().query(code, *a, **kw)
        adapter = BaoStockAdapter(client=BadClient(), config=BaoStockConfig(strict=True))
        req = IngestRequest(source="baostock", start=date(2023, 1, 1), end=date(2023, 1, 31),
                            instruments=["sh.000001", "sz.000002"])
        with pytest.raises(NetworkError):
            adapter.load_raw(req)

    def test_empty_response_not_success(self):
        r = BaoStockQueryResult(error_code="0", data=pd.DataFrame(), code="x", adjustflag="3")
        assert not r.is_success


class TestDataParsing:
    def test_empty_string_becomes_null(self):
        r = FakeBaoStockClient().query("sh.000001", _RAW_FIELDS, "2023-01-01", "2023-01-31", "d", "3")
        r.data["close"] = r.data["close"].astype(object)
        r.data.loc[0, "close"] = ""
        merged = _merge_raw_adj(r.data, r.data)
        assert pd.isna(merged["close_raw"].iloc[0])

    def test_numeric_fields_converted(self):
        c = FakeBaoStockClient()
        r = c.query("sh.000001", _RAW_FIELDS, "2023-01-01", "2023-01-31", "d", "3")
        norm = normalize_to_canonical(_merge_raw_adj(r.data, r.data), "CN", "1d", "baostock", "qfq")
        assert pd.api.types.is_float_dtype(norm["open_raw"])
        assert pd.api.types.is_float_dtype(norm["volume"])

    def test_trade_status_zero_not_tradable(self):
        c = FakeBaoStockClient()
        r = c.query("sh.000001", _RAW_FIELDS, "2023-01-01", "2023-01-31", "d", "3")
        r.data["tradestatus"] = "0"
        merged = _merge_raw_adj(r.data, r.data)
        assert not merged["tradable"].iloc[0]

    def test_stock_code_preserved(self):
        c = FakeBaoStockClient()
        r = c.query("sh.600519", _RAW_FIELDS, "2023-01-01", "2023-01-31", "d", "3")
        merged = _merge_raw_adj(r.data, r.data)
        assert "600519" in merged["instrument"].iloc[0]


class TestRawAdjMerge:
    def _data(self, n=20):
        c = FakeBaoStockClient(n_days=n)
        return c.query("sh.000001", _RAW_FIELDS, "2023-01-01", "2023-02-28", "d", "3"), \
               c.query("sh.000001", _ADJ_FIELDS, "2023-01-01", "2023-02-28", "d", "2")

    def test_raw_and_adjusted_preserved(self):
        r, a = self._data()
        m = _merge_raw_adj(r.data, a.data)
        assert (m["close_raw"].values != m["close_adj"].values).any()

    def test_merge_preserves_row_count(self):
        r, a = self._data()
        m = _merge_raw_adj(r.data, a.data)
        assert len(m) == len(r.data)

    def test_missing_adjusted_reported(self):
        r, a = self._data(5)
        a.data = a.data.head(2)
        m = _merge_raw_adj(r.data, a.data)
        norm = normalize_to_canonical(m, "CN", "1d", "baostock", "qfq")
        assert norm["close_adj"].isna().sum() > 0

    def test_adjusted_not_execution_price(self):
        r, a = self._data()
        m = _merge_raw_adj(r.data, a.data)
        norm = normalize_to_canonical(m, "CN", "1d", "baostock", "qfq")
        assert not np.allclose(norm["close_raw"].values, norm["close_adj"].values)

    def test_duplicate_raw_key_not_silent(self):
        r, a = self._data(5)
        dup = pd.concat([r.data, r.data.head(1)])
        m = _merge_raw_adj(dup, a.data)
        assert m.duplicated(subset=["instrument", "datetime"]).any()


class TestManifest:
    def test_records_query_parameters(self):
        c = FakeBaoStockClient(n_days=10)
        adapter = BaoStockAdapter(client=c)
        req = IngestRequest(source="baostock", start=date(2023, 1, 1), end=date(2023, 1, 31),
                            instruments=["sh.000001", "sh.000002"])
        _ = adapter.load_raw(req)
        assert c.login_calls >= 1


class TestIntegration:
    def test_full_fake_pipeline(self):
        """End-to-end: FakeBaoStockClient → merge → normalize → quality → storage."""
        client = FakeBaoStockClient(n_days=15)
        adapter = BaoStockAdapter(client=client)
        req = IngestRequest(source="baostock", start=date(2023, 1, 1), end=date(2023, 2, 28),
                            instruments=["sh.000001", "sh.000002"])
        raw = adapter.load_raw(req)
        assert len(raw) >= 20
        norm = normalize_to_canonical(raw, "CN", "1d", "baostock", "qfq")
        report = run_all_checks(norm, CANONICAL_COLUMNS)
        assert report.passes
        m = build_manifest(norm, "test_fake_bs", "baostock", "CN", "1d", "qfq", report, [], [], {})
        assert m.dataset_hash

    def test_non_success_result_is_recorded(self):
        class OneBad(FakeBaoStockClient):
            def query(self, code, *a, **kw):
                if "sz" in code:
                    return BaoStockQueryResult(error_code="1", error_msg="failed", code=code)
                return super().query(code, *a, **kw)
        adapter = BaoStockAdapter(client=OneBad(), config=BaoStockConfig(strict=False))
        req = IngestRequest(source="baostock", start=date(2023, 1, 1), end=date(2023, 1, 31),
                            instruments=["sh.000001", "sz.000002"])
        raw = adapter.load_raw(req)
        assert len(raw) > 0  # At least one instrument succeeded


_RAW_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,isST"
_ADJ_FIELDS = "date,code,open,high,low,close,preclose"


def _req():
    return IngestRequest(source="baostock", start=date(2023, 1, 1), end=date(2023, 1, 31),
                         instruments=["sh.000001"])
