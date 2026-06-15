import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from alphacraft.expression.nodes import Node
from alphacraft.expression.analyzer import ASTAnalyzer
from alphacraft.expression.parser import ExpressionParser

# ---------------------------------------------------------------------------
# Singleton parser (avoids rebuilding grammar on every call)
# ---------------------------------------------------------------------------

_parser: ExpressionParser | None = None


def _get_parser() -> ExpressionParser:
    global _parser
    if _parser is None:
        _parser = ExpressionParser()
    return _parser


# ---------------------------------------------------------------------------
# Factor lifecycle states
# ---------------------------------------------------------------------------

class FactorLifecycle(str, Enum):
    BIRTH = "birth"         # just discovered, not yet validated
    GROWTH = "growth"       # passed initial IC threshold
    MATURITY = "maturity"   # stable IC, production candidate
    DECLINE = "decline"     # IC trending down, under watch
    DEAD = "dead"           # IC below threshold, retired


# ---------------------------------------------------------------------------
# Factor record
# ---------------------------------------------------------------------------

@dataclass
class FactorRecord:
    """Mutable performance state for a factor registered in the zoo.

    Identity fields (id, expression_str, structural_hash) are set once
    at registration and should not be mutated by external code.
    """

    id: str
    expression_str: str
    structural_hash: str
    hypothesis: str
    created_at: datetime = field(default_factory=datetime.now)
    lifecycle: FactorLifecycle = FactorLifecycle.BIRTH
    best_ic: float = 0.0
    best_icir: float = 0.0
    best_sharpe: float = 0.0
    best_rank_ic: float = 0.0
    history: list[dict] = field(default_factory=list)
    debate_verdict: str | None = None
    tags: list[str] = field(default_factory=list)
    variables_used: list[str] = field(default_factory=list)
    complexity: int = 0


# ---------------------------------------------------------------------------
# Factor Zoo — central registry with lifecycle + dedup
# ---------------------------------------------------------------------------

class FactorZoo:
    """Registry of all discovered factors with lifecycle management."""

    def __init__(
        self,
        similarity_threshold: int = 8,
        decay_warning_ic: float = 0.015,
        max_size: int = 1000,
    ):
        self._factors: dict[str, FactorRecord] = {}
        self._hash_index: dict[str, str] = {}
        self._sub_hash_index: dict[str, set[str]] = {}  # sub-hash → factor_ids
        self.similarity_threshold = similarity_threshold
        self.decay_warning_ic = decay_warning_ic
        self.max_size = max_size

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(
        self,
        expression: Node,
        hypothesis: str = "",
        debate_verdict: str | None = None,
    ) -> str:
        """Register a new factor expression.

        Returns the factor ID. If a structurally-identical or near-duplicate
        factor already exists, returns its ID instead.
        """
        struct_hash = ASTAnalyzer.structural_hash(expression)

        # Exact structural match
        if struct_hash in self._hash_index:
            return self._hash_index[struct_hash]

        # Candidate search via inverted sub-hash index (avoids O(n) scan)
        sub_hashes = _collect_all_sub_hashes(expression)
        candidate_ids: set[str] = set()
        for sh in sub_hashes:
            if sh in self._sub_hash_index:
                candidate_ids.update(self._sub_hash_index[sh])

        # Score only candidates
        for fid in candidate_ids:
            record = self._factors[fid]
            existing = _parse_record(record)
            if existing is not None and ASTAnalyzer.is_duplicate(
                expression, existing, self.similarity_threshold
            ):
                return fid

        # Enforce max size — evict lowest-IC dead factor, then lowest-IC overall
        if len(self._factors) >= self.max_size:
            self._evict_one()

        fid = str(uuid.uuid4())[:8]
        variables = sorted(ASTAnalyzer.extract_variables(expression))
        complexity = ASTAnalyzer.count_operators(expression)

        record = FactorRecord(
            id=fid,
            expression_str=str(expression),
            structural_hash=struct_hash,
            hypothesis=hypothesis,
            debate_verdict=debate_verdict,
            variables_used=variables,
            complexity=complexity,
        )
        self._factors[fid] = record
        self._hash_index[struct_hash] = fid

        # Update inverted index
        for sh in sub_hashes:
            self._sub_hash_index.setdefault(sh, set()).add(fid)

        return fid

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------

    def contains(self, factor_id: str) -> bool:
        return factor_id in self._factors

    def __contains__(self, factor_id: str) -> bool:
        return factor_id in self._factors

    def get(self, factor_id: str) -> FactorRecord:
        if factor_id not in self._factors:
            raise KeyError(f"Factor not found: {factor_id}")
        return self._factors[factor_id]

    def size(self) -> int:
        return len(self._factors)

    def list_all(self) -> list[str]:
        return list(self._factors.keys())

    # ------------------------------------------------------------------
    # Performance tracking & lifecycle
    # ------------------------------------------------------------------

    def update_performance(
        self,
        factor_id: str,
        ic: float,
        icir: float,
        sharpe: float,
        rank_ic: float = 0.0,
    ) -> None:
        """Record new performance observation and re-evaluate lifecycle."""
        record = self.get(factor_id)
        record.history.append({
            "date": datetime.now().isoformat(),
            "ic": ic,
            "icir": icir,
            "sharpe": sharpe,
            "rank_ic": rank_ic,
        })

        # Update bests
        if ic > record.best_ic:
            record.best_ic = ic
        if icir > record.best_icir:
            record.best_icir = icir
        if sharpe > record.best_sharpe:
            record.best_sharpe = sharpe
        if rank_ic > record.best_rank_ic:
            record.best_rank_ic = rank_ic

        # Lifecycle — requires >= 20 observations for stability
        n = len(record.history)
        if n >= 20:
            recent_vals = [h["ic"] for h in record.history[-20:]]
            # EMA-weighted mean (half-life ~ 10 obs, α ≈ 0.067)
            ema_ic = _ema(recent_vals, alpha=0.067)
            ic_vol = _std_dev(recent_vals)

            if ema_ic < 0:
                record.lifecycle = FactorLifecycle.DEAD
            elif ema_ic < self.decay_warning_ic:
                record.lifecycle = FactorLifecycle.DECLINE
            elif ema_ic > 0.03 and ic_vol < 0.02:
                record.lifecycle = FactorLifecycle.MATURITY
            else:
                record.lifecycle = FactorLifecycle.GROWTH

    # ------------------------------------------------------------------
    # Similarity search
    # ------------------------------------------------------------------

    def find_similar(
        self,
        expression: Node,
        threshold: int | None = None,
    ) -> list[str]:
        """Return IDs of factors structurally similar to *expression*."""
        threshold = threshold or self.similarity_threshold
        similar: list[str] = []
        for fid, record in self._factors.items():
            existing = _parse_record(record)
            if existing is not None and ASTAnalyzer.is_duplicate(
                expression, existing, threshold
            ):
                similar.append(fid)
        return similar

    def find_similar_by_topology(
        self,
        expression: Node,
        threshold: int | None = None,
    ) -> list[str]:
        """Find factors with similar function topology (ignoring variable choice)."""
        threshold = threshold or self.similarity_threshold
        similar: list[str] = []
        for fid, record in self._factors.items():
            existing = _parse_record(record)
            if existing is not None and ASTAnalyzer.topology_match_count(
                expression, existing
            ) >= threshold:
                similar.append(fid)
        return similar

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def get_active(self) -> list[str]:
        """Return IDs of all non-dead factors."""
        return [
            fid for fid, r in self._factors.items()
            if r.lifecycle != FactorLifecycle.DEAD
        ]

    def get_by_lifecycle(self, stage: FactorLifecycle) -> list[str]:
        return [
            fid for fid, r in self._factors.items()
            if r.lifecycle == stage
        ]

    def get_top_by_ic(self, n: int = 10) -> list[FactorRecord]:
        """Return top-N factors sorted by best IC (active only)."""
        active = [self._factors[fid] for fid in self.get_active()]
        active.sort(key=lambda r: r.best_ic, reverse=True)
        return active[:n]

    # ------------------------------------------------------------------
    # Eviction
    # ------------------------------------------------------------------

    def _evict_one(self) -> None:
        """Remove the least valuable factor to stay within max_size."""
        # Prefer dead factors, then lowest best_ic
        dead = [fid for fid, r in self._factors.items()
                if r.lifecycle == FactorLifecycle.DEAD]
        if dead:
            victim = min(dead, key=lambda fid: self._factors[fid].best_ic)
        else:
            victim = min(self._factors, key=lambda fid: self._factors[fid].best_ic)
        self._remove(victim)

    def _remove(self, factor_id: str) -> None:
        """Remove a factor and clean up indices."""
        record = self._factors.pop(factor_id, None)
        if record is None:
            return
        self._hash_index.pop(record.structural_hash, None)
        # Clean inverted index
        for sh, fids in list(self._sub_hash_index.items()):
            fids.discard(factor_id)
            if not fids:
                del self._sub_hash_index[sh]


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _parse_record(record: FactorRecord) -> Node | None:
    """Re-parse a stored expression string using cached parser."""
    try:
        return _get_parser().parse(record.expression_str)
    except (ValueError, Exception):
        # Only catch ValueError from parser; Exception kept as safety net
        # for unexpected corruption of stored strings
        return None


def _collect_all_sub_hashes(node: Node) -> set[str]:
    """Collect structural hashes of all sub-trees (root + children)."""
    hashes: set[str] = {ASTAnalyzer.structural_hash(node)}
    for child in node.children():
        hashes.update(_collect_all_sub_hashes(child))
    return hashes


def _ema(values: list[float], alpha: float = 0.067) -> float:
    """Exponential moving average of *values* (most recent last)."""
    ema = values[0]
    for v in values[1:]:
        ema = alpha * v + (1 - alpha) * ema
    return ema


def _std_dev(values: list[float]) -> float:
    """Population standard deviation."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    variance = sum((v - mean) ** 2 for v in values) / n
    return variance ** 0.5
