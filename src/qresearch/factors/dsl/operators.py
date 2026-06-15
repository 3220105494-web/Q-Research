"""Operator registry — defines all allowed operators with signatures."""

from dataclasses import dataclass
from enum import StrEnum


class OpCategory(StrEnum):
    MATH = "math"
    TIME_SERIES = "time_series"
    CROSS_SECTIONAL = "cross_sectional"


@dataclass(frozen=True)
class OpSignature:
    name: str
    arity: int
    arg_types: list[str]  # "expression" | "positive_integer" | "integer" | "fraction"
    category: OpCategory
    causal: bool = True
    version: str = "1"


_DSL_VERSION = "1"
_OPS: dict[str, OpSignature] = {}

for _n, _a, _t, _c in [
    # Math
    ("ADD", 2, ["expression", "expression"], OpCategory.MATH),
    ("SUB", 2, ["expression", "expression"], OpCategory.MATH),
    ("MUL", 2, ["expression", "expression"], OpCategory.MATH),
    ("DIV", 2, ["expression", "expression"], OpCategory.MATH),
    ("NEG", 1, ["expression"], OpCategory.MATH),
    ("ABS", 1, ["expression"], OpCategory.MATH),
    ("LOG", 1, ["expression"], OpCategory.MATH),
    ("SIGN", 1, ["expression"], OpCategory.MATH),
    ("MIN", 2, ["expression", "expression"], OpCategory.MATH),
    ("MAX", 2, ["expression", "expression"], OpCategory.MATH),
    # Time-series
    ("REF", 2, ["expression", "positive_integer"], OpCategory.TIME_SERIES),
    ("DELTA", 2, ["expression", "positive_integer"], OpCategory.TIME_SERIES),
    ("RETURN", 2, ["expression", "positive_integer"], OpCategory.TIME_SERIES),
    ("TS_MEAN", 2, ["expression", "positive_integer"], OpCategory.TIME_SERIES),
    ("TS_STD", 2, ["expression", "positive_integer"], OpCategory.TIME_SERIES),
    ("TS_MIN", 2, ["expression", "positive_integer"], OpCategory.TIME_SERIES),
    ("TS_MAX", 2, ["expression", "positive_integer"], OpCategory.TIME_SERIES),
    ("TS_SUM", 2, ["expression", "positive_integer"], OpCategory.TIME_SERIES),
    ("TS_RANK", 2, ["expression", "positive_integer"], OpCategory.TIME_SERIES),
    ("TS_CORR", 3, ["expression", "expression", "positive_integer"], OpCategory.TIME_SERIES),
    ("TS_COV", 3, ["expression", "expression", "positive_integer"], OpCategory.TIME_SERIES),
    ("EMA", 2, ["expression", "positive_integer"], OpCategory.TIME_SERIES),
    # Cross-sectional
    ("CS_RANK", 1, ["expression"], OpCategory.CROSS_SECTIONAL),
    ("CS_ZSCORE", 1, ["expression"], OpCategory.CROSS_SECTIONAL),
    ("WINSORIZE", 3, ["expression", "fraction", "fraction"], OpCategory.CROSS_SECTIONAL),
]:
    _OPS[_n] = OpSignature(name=_n, arity=_a, arg_types=_t, category=_c)


def get_registry() -> dict[str, OpSignature]:
    return dict(_OPS)


def get_version() -> str:
    return _DSL_VERSION
