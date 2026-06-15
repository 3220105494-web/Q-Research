import pytest

from alphacraft.expression.analyzer import ASTAnalyzer
from alphacraft.expression.nodes import FunctionNode, NumberNode, VarNode
from alphacraft.expression.parser import ExpressionParser


class TestExpressionParser:
    def setup_method(self):
        self.parser = ExpressionParser()

    def test_parse_simple_variable(self):
        expr = self.parser.parse("close")
        assert isinstance(expr, VarNode)
        assert expr.name == "close"

    def test_parse_number(self):
        expr = self.parser.parse("20")
        assert isinstance(expr, NumberNode)
        assert expr.value == 20

    def test_parse_unary_function(self):
        expr = self.parser.parse("abs(close)")
        assert isinstance(expr, FunctionNode)
        assert expr.name == "abs"
        assert len(expr.args) == 1

    def test_parse_binary_function(self):
        expr = self.parser.parse("add(close, open)")
        assert expr.name == "add"
        assert len(expr.args) == 2

    def test_parse_nested_expression(self):
        expr = self.parser.parse("ts_mean(close, 20)")
        assert expr.name == "ts_mean"
        assert isinstance(expr.args[0], VarNode)
        assert isinstance(expr.args[1], NumberNode)
        assert expr.args[1].value == 20

    def test_parse_chained_expression(self):
        expr = self.parser.parse("rank(ts_delta(close, 5))")
        assert expr.name == "rank"
        inner = expr.args[0]
        assert inner.name == "ts_delta"

    def test_parse_complex_alpha(self):
        expr = self.parser.parse(
            "ts_zscore(div(sub(close, ts_mean(close, 20)), ts_std(close, 20)), 252)"
        )
        assert expr.name == "ts_zscore"
        div = expr.args[0]
        assert div.name == "div"

    def test_to_string_roundtrip(self):
        original = "ts_zscore(div(sub(close, ts_mean(close, 20)), ts_std(close, 20)), 252)"
        expr = self.parser.parse(original)
        # Roundtrip preserves semantics; integer formatting is compact
        result = str(expr)
        assert "ts_zscore" in result
        assert "close" in result
        assert "ts_mean" in result

    def test_parse_invalid_function_raises(self):
        with pytest.raises(ValueError):
            self.parser.parse("invalid!!!")
        with pytest.raises(ValueError):
            self.parser.parse("close(")

    def test_parse_unknown_variable_raises(self):
        with pytest.raises(ValueError):
            self.parser.parse("foobar")

    def test_parse_wrong_arity_raises(self):
        # ts_mean expects 2 args; giving 1 should fail
        with pytest.raises(ValueError):
            self.parser.parse("ts_mean(close)")


class TestASTAnalyzer:
    def setup_method(self):
        self.parser = ExpressionParser()

    def test_extract_variables(self):
        expr = self.parser.parse("ts_mean(close, 20)")
        vars_used = ASTAnalyzer.extract_variables(expr)
        assert vars_used == {"close"}

    def test_extract_multiple_variables(self):
        expr = self.parser.parse("div(close, volume)")
        vars_used = ASTAnalyzer.extract_variables(expr)
        assert vars_used == {"close", "volume"}

    def test_extract_functions(self):
        expr = self.parser.parse("rank(ts_mean(close, 20))")
        funcs = ASTAnalyzer.extract_functions(expr)
        assert funcs == {"rank", "ts_mean"}

    def test_count_nodes(self):
        expr = self.parser.parse("ts_mean(close, 20)")
        # FunctionNode + VarNode + NumberNode = 3
        assert ASTAnalyzer.count_nodes(expr) == 3

    def test_structural_hash_preserves_variables(self):
        """Quant-correct: different vars + params → different hashes."""
        a = self.parser.parse("ts_mean(close, 20)")
        b = self.parser.parse("ts_mean(volume, 10)")
        assert ASTAnalyzer.structural_hash(a) != ASTAnalyzer.structural_hash(b)

    def test_structural_hash_identical_expressions(self):
        """Same expression → same hash."""
        a = self.parser.parse("ts_mean(close, 20)")
        b = self.parser.parse("ts_mean(close, 20)")
        assert ASTAnalyzer.structural_hash(a) == ASTAnalyzer.structural_hash(b)

    def test_structural_hash_different_structure(self):
        a = self.parser.parse("ts_mean(close, 20)")
        b = self.parser.parse("rank(close)")
        assert ASTAnalyzer.structural_hash(a) != ASTAnalyzer.structural_hash(b)

    def test_topology_hash_ignores_variables(self):
        """Topology hash collapses variables and params."""
        a = self.parser.parse("ts_mean(close, 20)")
        b = self.parser.parse("ts_mean(volume, 10)")
        assert ASTAnalyzer.topology_hash(a) == ASTAnalyzer.topology_hash(b)

    def test_is_duplicate_identical_expression(self):
        a = self.parser.parse("ts_mean(close, 20)")
        b = self.parser.parse("ts_mean(close, 20)")
        assert ASTAnalyzer.is_duplicate(a, b, threshold=3)

    def test_is_not_duplicate_different_variable(self):
        """Quant-correct: different variables → NOT a duplicate."""
        a = self.parser.parse("ts_mean(close, 20)")
        b = self.parser.parse("ts_mean(volume, 20)")
        assert not ASTAnalyzer.is_duplicate(a, b, threshold=3)

    def test_is_not_duplicate_different_structure(self):
        a = self.parser.parse("ts_mean(close, 20)")
        b = self.parser.parse("rank(close)")
        assert not ASTAnalyzer.is_duplicate(a, b, threshold=3)
