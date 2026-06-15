"""Characterization tests for legacy AlphaCraft ExpressionParser.
These tests lock in current behavior before refactoring.
"""

import pytest

from alphacraft.expression.nodes import FunctionNode, NumberNode, VarNode
from alphacraft.expression.parser import ExpressionParser


class TestParserCharacterization:
    """Tests that must pass before and after refactoring."""

    def setup_method(self):
        self.parser = ExpressionParser()

    def test_simple_variable(self):
        assert isinstance(self.parser.parse("close"), VarNode)

    def test_number_integer(self):
        assert isinstance(self.parser.parse("20"), NumberNode)
        assert self.parser.parse("20").value == 20.0

    def test_unary_function(self):
        node = self.parser.parse("abs(close)")
        assert isinstance(node, FunctionNode)
        assert node.name == "abs"
        assert len(node.args) == 1

    def test_nested_expression(self):
        node = self.parser.parse("ts_mean(close, 20)")
        assert node.name == "ts_mean"
        assert isinstance(node.args[0], VarNode)
        assert isinstance(node.args[1], NumberNode)

    def test_chained_expression(self):
        node = self.parser.parse("rank(ts_delta(close, 5))")
        assert node.name == "rank"
        assert node.args[0].name == "ts_delta"

    def test_complex_alpha(self):
        expr = "ts_zscore(div(sub(close, ts_mean(close, 20)), ts_std(close, 20)), 252)"
        node = self.parser.parse(expr)
        assert node.name == "ts_zscore"
        assert str(node) == expr

    def test_unknown_function_raises(self):
        with pytest.raises(ValueError):
            self.parser.parse("unknown_func(close)")

    def test_unknown_variable_raises(self):
        with pytest.raises(ValueError):
            self.parser.parse("foobar")

    def test_wrong_arity_raises(self):
        with pytest.raises(ValueError):
            self.parser.parse("ts_mean(close)")  # needs 2 args

    def test_empty_expression_raises(self):
        with pytest.raises(ValueError):
            self.parser.parse("")

    def test_parse_returns_deterministic(self):
        a = self.parser.parse("rank(ts_delta(close, 20))")
        b = self.parser.parse("rank(ts_delta(close, 20))")
        assert str(a) == str(b)

    def test_all_101_alphas_parse(self):
        from alphacraft.alpha_101 import ALPHA_101
        for a in ALPHA_101:
            try:
                self.parser.parse(a["expression"])
            except ValueError as e:
                pytest.fail(f"Failed to parse {a['id']}: {e}")

    def test_hash_stability(self):
        """Structural hashes must be stable across runs."""
        from alphacraft.expression.analyzer import ASTAnalyzer
        node = self.parser.parse("rank(ts_delta(close, 20))")
        h1 = ASTAnalyzer.structural_hash(node)
        h2 = ASTAnalyzer.structural_hash(node)
        assert h1 == h2
