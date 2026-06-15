"""Tests for leakage scanner."""
import pytest

from qresearch.factors.dsl.leakage import scan
from qresearch.factors.dsl.parser import FactorParser


class TestLeakage:
    def setup_method(self):
        self.p = FactorParser()

    def test_clean_expression(self):
        n = self.p.parse("CS_RANK(NEG(RETURN(CLOSE_ADJ, 5)))")
        r = scan(n)
        assert r.passes

    def test_raw_price_warning(self):
        n = self.p.parse("CS_RANK(NEG(DELTA(CLOSE_RAW, 5)))")
        r = scan(n)
        assert any(i.code == "RAW_PRICE_WARNING" for i in r.issues)

    def test_forbidden_field_blocked_by_parser(self):
        from qresearch.factors.exceptions import ParseError
        with pytest.raises(ParseError):
            self.p.parse("CS_RANK(FORWARD_RETURN)")

    def test_adjusted_fields_no_warning(self):
        n = self.p.parse("CS_RANK(TS_MEAN(CLOSE_ADJ, 20))")
        r = scan(n)
        assert r.passes
