import logging

from pyparsing import (
    Word,
    alphas,
    alphanums,
    Forward,
    Group,
    Literal,
    DelimitedList,
    ParseResults,
    ParseException,
    ParserElement,
    Regex,
)

from .function_lib import BUILTIN_FUNCTIONS, BUILTIN_VARIABLES
from .nodes import Node, VarNode, NumberNode, FunctionNode

logger = logging.getLogger(__name__)


class ExpressionParser:
    """Parse alpha factor expression strings into AST nodes.

    Supports function-call syntax with comma-separated arguments:
        ts_mean(close, 20)
        rank(ts_delta(close, 5))
        ts_zscore(div(sub(close, ts_mean(close, 20)), ts_std(close, 20)), 252)
    """

    def __init__(self):
        ParserElement.enable_packrat()
        self._build_grammar()

    def _build_grammar(self):
        # ---- Tokens ----
        number = Regex(r"[+-]?(?:\d+\.?\d*|\d*\.\d+)").set_parse_action(
            lambda t: NumberNode(value=float(t[0]))
        )

        ident = Word(alphas + "_", alphanums + "_")
        varname = ident.copy()
        funcname = ident.copy()

        expr = Forward()

        # Function call:  funcname ( arg , arg , ... )
        arglist = DelimitedList(expr, delim=",")
        func_call = (
            funcname
            + Literal("(").suppress()
            + Group(arglist)
            + Literal(")").suppress()
        )
        func_call.set_parse_action(self._build_func_call)

        # Variable
        varname.set_parse_action(self._build_var)

        atom = number | func_call | varname
        expr <<= atom
        self._expr = expr

    # ---- Parse actions ----

    def _build_var(self, tokens: ParseResults) -> VarNode:
        name = tokens[0]
        if name not in BUILTIN_VARIABLES:
            raise ValueError(
                f"Unknown variable '{name}'. Allowed: {sorted(BUILTIN_VARIABLES)}"
            )
        return VarNode(name=name)

    def _build_func_call(self, tokens: ParseResults) -> FunctionNode:
        name = tokens[0]
        if name not in BUILTIN_FUNCTIONS:
            raise ValueError(
                f"Unknown function '{name}'. "
                f"Allowed: {sorted(BUILTIN_FUNCTIONS.keys())}"
            )
        func_def = BUILTIN_FUNCTIONS[name]
        args = tuple(tokens[1])

        if len(args) != len(func_def.arg_types):
            raise ValueError(
                f"Function '{name}' expects {len(func_def.arg_types)} "
                f"argument(s), got {len(args)}"
            )
        return FunctionNode(name=name, args=args)

    # ---- Public API ----

    def parse(self, expression: str) -> Node:
        """Parse a factor expression string into an AST.

        Raises ValueError if the expression is invalid.
        """
        if not expression or not expression.strip():
            raise ValueError("Empty expression")
        expr_str = expression.strip()
        try:
            result = self._expr.parse_string(expr_str, parse_all=True)
        except ParseException as e:
            raise ValueError(str(e)) from e
        if len(result) != 1:
            raise ValueError(f"Expected 1 root node, got {len(result)}")
        return result[0]
