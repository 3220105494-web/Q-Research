"""Factor registry — lightweight factor lifecycle tracking."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum


class FactorStatus(StrEnum):
    DRAFT = "draft"
    VALIDATED = "validated"
    EVALUATED = "evaluated"
    REJECTED = "rejected"
    ARCHIVED = "archived"


@dataclass
class FactorRecord:
    factor_hash: str
    canonical: str
    original_expression: str
    status: FactorStatus = FactorStatus.DRAFT
    dataset_id: str = ""
    row_count: int = 0
    valid_count: int = 0
    coverage: float = 0.0
    warnings: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)


class FactorRegistry:
    """In-memory registry of known factors."""

    def __init__(self):
        self._factors: dict[str, FactorRecord] = {}

    def register(self, factor_hash: str, canonical: str, original: str) -> FactorRecord:
        if factor_hash in self._factors:
            return self._factors[factor_hash]
        rec = FactorRecord(factor_hash=factor_hash, canonical=canonical, original_expression=original)
        self._factors[factor_hash] = rec
        return rec

    def get(self, factor_hash: str) -> FactorRecord | None:
        return self._factors.get(factor_hash)

    def set_evaluated(self, factor_hash: str, dataset_id: str, row_count: int, valid_count: int, coverage: float):
        rec = self._factors.get(factor_hash)
        if rec:
            rec.dataset_id = dataset_id
            rec.row_count = row_count
            rec.valid_count = valid_count
            rec.coverage = coverage
            rec.status = FactorStatus.EVALUATED

    def list_all(self) -> list[FactorRecord]:
        return list(self._factors.values())
