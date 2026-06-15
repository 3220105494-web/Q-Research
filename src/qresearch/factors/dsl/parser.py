"""Canonical factor DSL parser.

Parses expressions like:
    CS_RANK(NEG(RETURN(CLOSE_ADJ, 5)))
    ADD(CLOSE_ADJ, VOLUME)

Supports legacy lowercase aliases (with warnings).
"""

import logging

from pyparsing import (
    Forward,
    Group,
    Literal,
    ParseException,
    ParserElement,
    Regex,
    Word,
    alphanums,
    alphas,
    delimitedList,
)

from qresearch.factors.dsl.ast import (
    BinaryOpNode,
    CrossSectionalOpNode,
    FieldNode,
    Node,
    NumberNode,
    TimeSeriesOpNode,
    UnaryOpNode,
)
from qresearch.factors.dsl.operators import get_registry
from qresearch.factors.dsl.tokens import CANONICAL_FIELDS, FORBIDDEN_FIELDS, LEGACY_ALIASES
from qresearch.factors.exceptions import ParseError

logger = logging.getLogger(__name__)
_REGISTRY = get_registry()

ParserElement.enable_packrat()


class FactorParser:
    """Parse factor expression strings into typed AST."""

    def __init__(self):
        self._warnings: list[str] = []
        self._build_grammar()

    @property
    def warnings(self) -> list[str]:
        return list(self._warnings)

    def _resolve_field(self, raw: str) -> str:
        upper = raw.upper()
        if upper in CANONICAL_FIELDS:
            return upper
        upper = raw.upper()
        if upper in FORBIDDEN_FIELDS:
            raise ParseError(f"Forbidden field: {raw}")
        # Try legacy alias
        lower = raw.lower()
        if lower in LEGACY_ALIASES:
            canonical = LEGACY_ALIASES[lower]
            self._warnings.append(f"LEGACY_ALIAS_USED: {raw} → {canonical}")
            return canonical
        raise ParseError(f"Unknown field: {raw}")

    def _resolve_op(self, raw: str) -> str:
        upper = raw.upper()
        if upper in _REGISTRY:
            return upper
        lower = raw.lower()
        if lower in LEGACY_ALIASES:
            canonical = LEGACY_ALIASES[lower]
            if canonical in _REGISTRY:
                self._warnings.append(f"LEGACY_ALIAS_USED: {raw} → {canonical}")
                return canonical
        raise ParseError(f"Unknown operator: {raw}")

    def _build_grammar(self):
        number = Regex(r"[+-]?\d+(?:\.\d+)?").setParseAction(lambda t: NumberNode(value=float(t[0])))
        ident = Word(alphas, alphanums + "_")
        field_node = ident.copy()
        func_node = ident.copy()
        expr = Forward()
        arglist = delimitedList(expr, delim=",")
        func_call = func_node + Literal("(").suppress() + Group(arglist) + Literal(")").suppress()
        func_call.setParseAction(self._build_call)
        field_node.setParseAction(self._build_field)
        atom = number | func_call | field_node
        expr <<= atom
        self._expr = expr

    def _build_field(self, tokens):
        raw = tokens[0]
        return FieldNode(name=self._resolve_field(raw))

    def _build_call(self, tokens):
        raw_op = tokens[0]
        canonical = self._resolve_op(raw_op)
        args = list(tokens[1])
        sig = _REGISTRY[canonical]
        if len(args) != sig.arity:
            raise ParseError(f"{canonical}: expected {sig.arity} args, got {len(args)}")
        # Validate arg types
        for i, (arg, atype) in enumerate(zip(args, sig.arg_types)):
            if atype == "positive_integer":
                if not isinstance(arg, NumberNode):
                    raise ParseError(f"{canonical}: arg {i+1} must be a positive integer")
                val = arg.value
                if val != int(val) or val < 1:
                    raise ParseError(f"{canonical}: arg {i+1} must be positive integer, got {val}")
            elif atype == "integer":
                if not isinstance(arg, NumberNode) or arg.value != int(arg.value):
                    raise ParseError(f"{canonical}: arg {i+1} must be an integer")
            elif atype == "fraction":
                if not isinstance(arg, NumberNode):
                    raise ParseError(f"{canonical}: arg {i+1} must be a number")
                v = arg.value
                if v < 0 or v > 1:
                    raise ParseError(f"{canonical}: arg {i+1} must be in [0,1], got {v}")

        # Build typed node
        cat = sig.category
        if cat == "math":
            if len(args) == 1:
                return UnaryOpNode(op=canonical, operand=args[0])
            return BinaryOpNode(op=canonical, left=args[0], right=args[1])
        elif cat == "time_series":
            if len(args) == 3:
                return TimeSeriesOpNode(op=canonical, operand=args[0], operand2=args[1], window=int(args[2].value))
            return TimeSeriesOpNode(op=canonical, operand=args[0], window=int(args[1].value))
        elif cat == "cross_sectional":
            if len(args) == 3:
                return CrossSectionalOpNode(op=canonical, operand=args[0], lower=float(args[1].value), upper=float(args[2].value))
            return CrossSectionalOpNode(op=canonical, operand=args[0])

    def parse(self, expression: str) -> Node:
        self._warnings = []
        if not expression or not expression.strip():
            raise ParseError("Empty expression")
        try:
            result = self._expr.parseString(expression.strip(), parseAll=True)
        except ParseException as e:
            raise ParseError(str(e)) from e
        if len(result) != 1:
            raise ParseError(f"Expected 1 root, got {len(result)}")
        return result[0]
