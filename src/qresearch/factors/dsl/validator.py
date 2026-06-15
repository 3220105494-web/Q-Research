"""Combined validation: parse → canonicalize → check signatures → scan leakage → check complexity."""

from dataclasses import dataclass, field

from qresearch.factors.dsl.canonicalizer import canonicalize
from qresearch.factors.dsl.complexity import ComplexityReport
from qresearch.factors.dsl.complexity import check as complexity_check
from qresearch.factors.dsl.leakage import LeakageReport
from qresearch.factors.dsl.leakage import scan as leakage_scan
from qresearch.factors.dsl.parser import FactorParser


@dataclass
class ValidationResult:
    valid: bool
    canonical: str = ""
    ast_node = None
    fields: list[str] = field(default_factory=list)
    operators: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    leakage: LeakageReport | None = None
    complexity: ComplexityReport | None = None


def validate(expression: str, complexity_config: dict | None = None) -> ValidationResult:
    errors = []
    warnings = []
    parser = FactorParser()

    try:
        ast_node = parser.parse(expression)
    except Exception as e:
        return ValidationResult(valid=False, errors=[str(e)], warnings=list(parser.warnings))

    warnings.extend(parser.warnings)

    try:
        canonical = canonicalize(ast_node)
    except Exception as e:
        errors.append(f"Canonicalization failed: {e}")
        canonical = ""

    leakage = leakage_scan(ast_node)
    if leakage and not leakage.passes:
        for i in leakage.blocking_issues:
            errors.append(f"Leakage[{i.code}]: {i.message}")
    if leakage:
        for i in leakage.issues:
            if i.severity == "warning":
                warnings.append(f"Leakage[{i.code}]: {i.message}")

    complexity = complexity_check(ast_node, expression, complexity_config)
    if complexity and not complexity.passes:
        for i in complexity.issues:
            errors.append(f"Complexity: {i}")

    # Extract fields and operators
    from qresearch.factors.dsl.complexity import _collect_fields, _count_operators
    fields_list = sorted(_collect_fields(ast_node))
    ops = _count_operators(ast_node)

    return ValidationResult(
        valid=len(errors) == 0,
        canonical=canonical, ast_node=ast_node,
        fields=fields_list, operators=sorted(ops.keys()),
        warnings=warnings, errors=errors,
        leakage=leakage, complexity=complexity,
    )
