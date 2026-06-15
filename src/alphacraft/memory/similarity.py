"""Factor similarity metrics — structural & cross-sectional.

These are supplementary similarity scores for the factor zoo. The primary
dedup path uses ``ASTAnalyzer.is_duplicate`` with the full structural hash.

All metrics work on parsed AST nodes (``alphacraft.expression.nodes.Node``).
"""

import numpy as np

from alphacraft.expression.nodes import Node, FunctionNode
from alphacraft.expression.analyzer import ASTAnalyzer

__all__ = ["jaccard_similarity", "cosine_similarity_structural"]


# Reuse the hash-collection from analyzer instead of duplicating.
from alphacraft.expression.analyzer import _collect_hashes as _all_sub_hashes


def jaccard_similarity(a: Node, b: Node) -> float:
    """Jaccard similarity of sub-tree structural-hash sets.

    Returns a value in [0, 1]. 1.0 means identical structure (same functions,
    same variables, same parameters). A result above 0.7 typically indicates
    the factors are close relatives.
    """
    a_h = _all_sub_hashes(a)
    b_h = _all_sub_hashes(b)
    if not a_h and not b_h:
        return 1.0
    inter = len(a_h & b_h)
    union = len(a_h | b_h)
    return inter / union if union > 0 else 0.0


def cosine_similarity_structural(a: Node, b: Node, n: int = 2) -> float:
    """Cosine similarity on function-name n-gram vectors.

    Captures function composition patterns independent of exact parameters.
    Returns a value in [0, 1].
    """
    a_ng = _function_ngrams(a, n)
    b_ng = _function_ngrams(b, n)
    keys = set(a_ng.keys()) | set(b_ng.keys())
    if not keys:
        return 1.0
    va = np.array([a_ng.get(k, 0) for k in keys], dtype=float)
    vb = np.array([b_ng.get(k, 0) for k in keys], dtype=float)
    dot = np.dot(va, vb)
    na = np.linalg.norm(va)
    nb = np.linalg.norm(vb)
    if na == 0 or nb == 0:
        return 0.0
    return float(dot / (na * nb))


def _function_ngrams(node: Node, n: int) -> dict[str, int]:
    """Extract function-name n-grams from the AST in DFS order."""
    names: list[str] = []
    _walk_names(node, names)
    ngrams: dict[str, int] = {}
    for i in range(len(names) - n + 1):
        key = "|".join(names[i : i + n])
        ngrams[key] = ngrams.get(key, 0) + 1
    return ngrams


def _walk_names(node: Node, acc: list[str]) -> None:
    if isinstance(node, FunctionNode):
        acc.append(node.name)
    for child in node.children():
        _walk_names(child, acc)
