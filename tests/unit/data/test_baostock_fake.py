"""Comprehensive BaoStock tests using fake client — no network."""
import numpy as np
import pandas as pd

from qresearch.data.normalization import normalize_to_canonical
from qresearch.data.quality import run_all_checks
from qresearch.data.schemas import CANONICAL_COLUMNS


class FakeBaoStockClient:
    def __init__(self):
        self.logged_in = False
        self.logged_out = False
        self.queries = []

    def login(self): self.logged_in = True; return _R(0, "success")
    def logout(self): self.logged_out = True; return _R(0, "success")

    def query_history_k_data_plus(self, code, fields, start_date, end_date, frequency, adjustflag):
        self.queries.append({"code": code, "flag": adjustflag})
        return _make(adjustflag)


class _R:
    def __init__(self, c, m): self.error_code = c; self.error_msg = m
    def _load(self, rows, cols): self._rows = rows; self._cursor = 0; self.fields = cols
    def next(self):
        if self._cursor >= len(self._rows): return False
        self._cursor += 1; return True
    def get_row_data(self): return self._rows[self._cursor - 1]


def _make(flag):
    r = _R("0", "")
    if flag == "3":
        r._load([["2023-01-03","000001","10.0","12.0","9.0","10.5","10.0","1e6","1e7","1.0","1","5.0","0"],
                 ["2023-01-04","000001","11.0","12.0","10.0","11.0","10.5","1.2e6","1.3e7","1.2","1","4.8","0"]],
                ["date","code","open","high","low","close","preclose","volume","amount","turn","tradestatus","pctChg","isST"])
    else:
        r._load([["2023-01-03","000001","100.0","120.0","90.0","100.0","100.0","2"],
                 ["2023-01-04","000001","110.0","120.0","100.0","110.0","100.0","2"]],
                ["date","code","open","high","low","close","preclose","adjustflag"])
    return r


def _merge(raw_df, adj_df):
    m = raw_df.merge(adj_df[["code","date","open","high","low","close","preclose"]],
                     on=["code","date"], how="left", suffixes=("","_adj"))
    m = m.rename(columns={"code":"instrument","date":"datetime",
                          "open":"open_raw","high":"high_raw","low":"low_raw",
                          "close":"close_raw","preclose":"preclose_raw",
                          "open_adj":"open_adj","high_adj":"high_adj",
                          "low_adj":"low_adj","close_adj":"close_adj"})
    if "preclose_adj" not in m.columns:
        m["preclose_adj"] = m["preclose_raw"]
    m["source"] = "baostock"; m["source_adjustment"] = "qfq"
    m["datetime"] = pd.to_datetime(m["datetime"]); m["instrument"] = m["instrument"].astype(str)
    return m


# ── Session ──
class TestSession:
    def test_login(self):
        c = FakeBaoStockClient(); c.login(); assert c.logged_in
    def test_logout(self):
        c = FakeBaoStockClient(); c.login(); c.logout(); assert c.logged_out
    def test_raw_uses_adjustflag_3(self):
        c = FakeBaoStockClient(); c.login()
        c.query_history_k_data_plus("sh.000001","","","","d","3")
        assert c.queries[0]["flag"] == "3"
    def test_adj_uses_adjustflag_2(self):
        c = FakeBaoStockClient(); c.login()
        c.query_history_k_data_plus("sh.000001","","","","d","2")
        assert c.queries[0]["flag"] == "2"

# ── Merge ──
class TestMerge:
    def _data(self):
        r = _make("3"); a = _make("2")
        return pd.DataFrame(r._rows, columns=r.fields), pd.DataFrame(a._rows, columns=a.fields)

    def test_raw_not_overwritten(self):
        raw, adj = self._data(); m = _merge(raw, adj)
        assert float(m["close_raw"].iloc[0]) == 10.5
        assert float(m["close_adj"].iloc[0]) == 100.0

    def test_adjusted_not_execution_price(self):
        raw, adj = self._data(); m = _merge(raw, adj)
        assert m["close_raw"].iloc[0] != m["close_adj"].iloc[0]

    def test_same_key_count(self):
        raw, adj = self._data(); m = _merge(raw, adj)
        assert len(m) == 2

    def test_adjusted_missing(self):
        raw, adj = self._data(); m = _merge(raw, adj.head(1))
        assert m["close_adj"].isna().sum() == 1

    def test_raw_missing_no_silent_join(self):
        raw, adj = self._data(); m = _merge(raw.head(1), adj)
        assert len(m) == 1  # left join

    def test_duplicate_keys_in_raw(self):
        raw, adj = self._data(); raw2 = pd.concat([raw, raw])
        m = _merge(raw2, adj)
        assert m.duplicated(subset=["instrument", "datetime"]).any()

    def test_empty_string_to_null(self):
        raw, adj = self._data(); raw.loc[0, "close"] = ""
        raw = raw.replace({"": np.nan}); m = _merge(raw, adj)
        assert pd.isna(m["close_raw"].iloc[0])

    def test_tradestatus_zero_not_tradable(self):
        raw, adj = self._data(); raw.loc[0, "tradestatus"] = "0"
        m = _merge(raw, adj); n = normalize_to_canonical(m,"CN","1d","baostock","qfq")
        n["tradable"] = n["trade_status"].astype(str) == "1"
        assert not n["tradable"].iloc[0]

    def test_stock_code_preserved(self):
        raw, adj = self._data(); m = _merge(raw, adj)
        assert m["instrument"].iloc[0] == "000001"

    def test_preserves_both_price_sets(self):
        raw, adj = self._data(); m = _merge(raw, adj)
        n = normalize_to_canonical(m,"CN","1d","baostock","qfq")
        assert "close_raw" in n.columns and "close_adj" in n.columns
        assert n["close_raw"].notna().all() and n["close_adj"].notna().all()

    def test_adjusted_gap_reported(self):
        raw, adj = self._data(); m = _merge(raw, adj.head(0))
        n = normalize_to_canonical(m,"CN","1d","baostock","qfq")
        r = run_all_checks(n, CANONICAL_COLUMNS)
        assert any("close_adj" in str(i.field) for i in r.issues if i.field)

# ── Integration ──
class TestBaoStockIntegration:
    def test_full_pipeline(self):
        r = _make("3"); a = _make("2")
        raw = pd.DataFrame(r._rows, columns=r.fields)
        adj = pd.DataFrame(a._rows, columns=a.fields)
        m = _merge(raw, adj)
        n = normalize_to_canonical(m,"CN","1d","baostock","qfq")
        assert len(n) == 2
        assert n["close_raw"].notna().all()
        assert n["close_adj"].notna().all()
        rpt = run_all_checks(n, CANONICAL_COLUMNS)
        assert rpt.passes
