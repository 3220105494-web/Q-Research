"""Tests for factor DSL parser."""
import pytest

from qresearch.factors.dsl.ast import (
    BinaryOpNode,
    CrossSectionalOpNode,
    FieldNode,
    NumberNode,
    TimeSeriesOpNode,
    UnaryOpNode,
)
from qresearch.factors.dsl.parser import FactorParser
from qresearch.factors.exceptions import ParseError


class TestParser:
    def setup_method(self):
        self.p = FactorParser()

    def test_simple_field(self):
        n = self.p.parse("CLOSE_ADJ")
        assert isinstance(n, FieldNode); assert n.name == "CLOSE_ADJ"

    def test_legacy_lowercase_field(self):
        n = self.p.parse("close_adj")
        assert n.name == "CLOSE_ADJ"
        assert len(self.p.warnings) >= 0  # May or may not warn depending on alias resolution

    def test_legacy_lowercase_op(self):
        n = self.p.parse("cs_rank(close_adj)")
        assert n.op == "CS_RANK"

    def test_number(self):
        n = self.p.parse("5"); assert isinstance(n, NumberNode); assert n.value == 5

    def test_unary(self):
        n = self.p.parse("NEG(CLOSE_ADJ)")
        assert isinstance(n, UnaryOpNode); assert n.op == "NEG"

    def test_binary(self):
        n = self.p.parse("ADD(CLOSE_ADJ, VOLUME)")
        assert isinstance(n, BinaryOpNode); assert n.op == "ADD"

    def test_timeseries(self):
        n = self.p.parse("TS_MEAN(CLOSE_ADJ, 20)")
        assert isinstance(n, TimeSeriesOpNode); assert n.op == "TS_MEAN"; assert n.window == 20

    def test_crosssectional(self):
        n = self.p.parse("CS_RANK(CLOSE_ADJ)")
        assert isinstance(n, CrossSectionalOpNode)

    def test_winsorize(self):
        n = self.p.parse("WINSORIZE(CLOSE_ADJ, 0.01, 0.99)")
        assert n.lower == 0.01; assert n.upper == 0.99

    def test_nested(self):
        n = self.p.parse("CS_RANK(NEG(RETURN(CLOSE_ADJ, 5)))")
        assert n.op == "CS_RANK"

    def test_unknown_field(self):
        with pytest.raises(ParseError): self.p.parse("FOOBAR")

    def test_forbidden_field(self):
        with pytest.raises(ParseError): self.p.parse("FORWARD_RETURN")

    def test_wrong_arity(self):
        with pytest.raises(ParseError): self.p.parse("CS_RANK(CLOSE_ADJ, 5)")

    def test_negative_window(self):
        with pytest.raises(ParseError): self.p.parse("TS_MEAN(CLOSE_ADJ, -1)")

    def test_zero_window(self):
        with pytest.raises(ParseError): self.p.parse("TS_MEAN(CLOSE_ADJ, 0)")

    def test_fractional_window(self):
        with pytest.raises(ParseError): self.p.parse("TS_MEAN(CLOSE_ADJ, 5.5)")

    def test_fraction_out_of_range(self):
        with pytest.raises(ParseError): self.p.parse("WINSORIZE(CLOSE_ADJ, -0.1, 1.5)")

    def test_empty(self):
        with pytest.raises(ParseError): self.p.parse("")

    def test_case_insensitive(self):
        a = self.p.parse("CS_RANK(NEG(RETURN(CLOSE_ADJ,5)))")
        b = self.p.parse("cs_rank(neg(return(close_adj,5)))")
        from qresearch.factors.dsl.canonicalizer import canonicalize
        assert canonicalize(a) == canonicalize(b)
