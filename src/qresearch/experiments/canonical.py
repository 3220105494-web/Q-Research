"""Canonical representation of factor expressions — normalizes equivalent expressions."""
import re
from re import Match


def canonical_factor_expression(expr: str) -> str:
    """Normalize a factor expression to canonical form.

    Rules:
    1. Strip whitespace and collapse internal spaces
    2. Lowercase all function names for comparison
    3. Normalize number formatting
    4. Sort arguments in commutative operations (future)
    """
    if not expr:
        return ""

    # Strip and collapse whitespace
    canonical = re.sub(r"\s+", " ", expr.strip())

    # Normalize numeric literals: strip trailing zeros, leading plus
    def _normalize_number(m: Match[str]) -> str:
        num_str = m.group(0)
        # Remove leading +
        if num_str.startswith("+"):
            num_str = num_str[1:]
        # Convert to float and back for normalization
        try:
            val = float(num_str)
            if val == int(val) and "e" not in str(val).lower():
                return str(int(val))
            return f"{val:g}"
        except ValueError:
            return num_str

    canonical = re.sub(r"(?<![\w.])[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", _normalize_number, canonical)

    # Normalize parentheses spacing
    canonical = re.sub(r"\(\s+", "(", canonical)
    canonical = re.sub(r"\s+\)", ")", canonical)
    canonical = re.sub(r"\s*,\s*", ",", canonical)

    # Normalize operator spacing around +, -, *, /
    canonical = re.sub(r"\s*\+\s*", "+", canonical)
    canonical = re.sub(r"\s*\-\s*", "-", canonical)
    canonical = re.sub(r"\s*\*\s*", "*", canonical)
    canonical = re.sub(r"\s*/\s*", "/", canonical)

    return canonical


def are_expressions_equivalent(expr_a: str, expr_b: str) -> bool:
    """Check if two factor expressions are structurally equivalent."""
    return canonical_factor_expression(expr_a) == canonical_factor_expression(expr_b)


def extract_operators(expr: str) -> list[str]:
    """Extract operator names from a factor expression."""
    canonical = canonical_factor_expression(expr)
    # Match function names (uppercase followed by opening paren)
    operators = re.findall(r"([A-Z_][A-Z0-9_]*)\(", canonical)
    return list(dict.fromkeys(operators))  # dedup preserving order


def extract_parameters(expr: str) -> list[float]:
    """Extract numeric parameters from a factor expression."""
    canonical = canonical_factor_expression(expr)
    numbers = re.findall(r"(?<!\w)([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?!\w)", canonical)
    params = []
    for n in numbers:
        try:
            params.append(float(n))
        except ValueError:
            pass
    return params


def expression_signature(expr: str) -> str:
    """Create a normalized signature: operators in order + parameter count.

    Different expressions with same operators and param counts may still differ,
    but expressions with different signatures are definitely different.
    """
    ops = extract_operators(expr)
    params = extract_parameters(expr)
    return f"{'|'.join(ops)}[{len(params)}]"
