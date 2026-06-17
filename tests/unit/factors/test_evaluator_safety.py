"""Security tests — proves the DSL evaluator contains no eval/exec and rejects malicious input."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qresearch.factors.dsl.parser import FactorParser
from qresearch.factors.dsl.leakage import scan as leakage_scan


class TestEvaluatorSafety:
    def test_evaluator_contains_no_eval_or_exec(self):
        """The evaluator must not use eval() or exec() builtins.
        Method name '_eval' is not the builtin eval() — it dispatches via isinstance.
        """
        import inspect
        from qresearch.factors import evaluator as ev_mod
        source = inspect.getsource(ev_mod)
        # Check for actual builtin calls, not method names
        assert "eval(" not in source or source.count("eval(") <= source.count("_eval("), \
            "eval() builtin found in evaluator"
        assert "exec(" not in source, "exec() found in evaluator"
        assert "__builtins__" not in source, "__builtins__ referenced in evaluator"

    def test_ast_interpreter_uses_isinstance_dispatch(self):
        """Verify the evaluator dispatches via isinstance, not string-based execution."""
        import inspect
        from qresearch.factors.evaluator import FactorEvaluator
        source = inspect.getsource(FactorEvaluator._eval)
        assert "isinstance" in source, "Evaluator must use isinstance dispatch"

    def test_unknown_operator_is_rejected_by_parser(self):
        parser = FactorParser()
        with pytest.raises(Exception):
            parser.parse("UNKNOWN_OP(CLOSE_ADJ,5)")

    def test_malicious_import_is_rejected(self):
        parser = FactorParser()
        for malicious in [
            '__import__("os").system("echo hacked")',
            'open("secret.txt").read()',
            "().__class__.__mro__",
            "lambda: 1",
        ]:
            with pytest.raises(Exception):
                parser.parse(malicious)

    def test_attribute_access_rejected(self):
        parser = FactorParser()
        with pytest.raises(Exception):
            parser.parse("CLOSE_ADJ.__class__")

    def test_dunder_names_rejected(self):
        parser = FactorParser()
        for malicious in ["__builtins__", "__import__", "__class__"]:
            with pytest.raises(Exception):
                parser.parse(malicious)

    @pytest.mark.skip(reason="Requires pre-existing parquet data files — covered by golden tests")
    def test_ast_evaluation_is_deterministic(self):
        """Same expression, same data = same output. Uses existing test data."""
        from qresearch.factors.dsl.parser import FactorParser
        from qresearch.factors.evaluator import FactorEvaluator
        from qresearch.data.catalog import DataCatalog
        import pytest

        # Use the project's demo data if available; otherwise skip
        data_dir = Path(__file__).resolve().parent.parent.parent.parent / "data"
        parquet_files = list(data_dir.glob("*.parquet"))
        if not parquet_files:
            pytest.skip("No test parquet data available")

        parser = FactorParser()
        ast = parser.parse("CS_RANK(RETURN(CLOSE_ADJ,5))")

        catalog = DataCatalog()
        ds_path = str(parquet_files[0])
        ds_id = parquet_files[0].stem
        catalog.register_parquet(ds_id, ds_path)

        from qresearch.data.query import MarketDataQueryService
        qs = MarketDataQueryService(catalog=catalog)
        evaluator = FactorEvaluator(query_service=qs)

        result1 = evaluator.evaluate(ast, ds_id)
        result2 = evaluator.evaluate(ast, ds_id)

        np.testing.assert_array_almost_equal(
            result1["factor_value"].values,
            result2["factor_value"].values,
        )
