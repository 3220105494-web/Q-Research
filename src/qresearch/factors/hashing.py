"""Factor hash — stable identifier for canonical factor expressions."""

import hashlib

from qresearch.factors.dsl.canonicalizer import canonicalize
from qresearch.factors.dsl.operators import get_version as registry_version


def compute_factor_hash(node_or_expr, parser=None) -> str:
    """Compute stable SHA256 hash of a factor expression.

    hash = SHA256(dsl_version + canonical_expression + registry_version)

    Does NOT include: dataset, created_at, user, file path.
    """
    if isinstance(node_or_expr, str):
        if parser is None:
            from qresearch.factors.dsl.parser import FactorParser
            parser = FactorParser()
        node = parser.parse(node_or_expr)
    else:
        node = node_or_expr

    canonical = canonicalize(node)
    dsl_ver = "1"
    reg_ver = registry_version()
    combined = f"{dsl_ver}|{canonical}|{reg_ver}"
    return hashlib.sha256(combined.encode()).hexdigest()[:16]
