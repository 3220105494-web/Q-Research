"""Evidence collector — gathers facts from artifacts and repository for critic rules."""
import hashlib
import uuid
from datetime import UTC, datetime
from typing import Any

from qresearch.critic.exceptions import TestEvidenceAccessForbiddenError
from qresearch.critic.models import CriticMode, EvidenceRecord, EvidenceScope


class EvidenceCollector:
    """Collects evidence from experiment artifacts and repository.
    Enforces scope isolation: TEST evidence forbidden in PRE_TEST mode.
    """

    def __init__(self, mode: CriticMode):
        self.mode = mode
        self._records: list[EvidenceRecord] = []

    def collect(
        self,
        source_type: str,
        source_id: str,
        scope: EvidenceScope,
        metric_name: str,
        value: Any,
    ) -> EvidenceRecord:
        """Collect one evidence record. Blocks TEST evidence in PRE_TEST mode."""
        if self.mode == CriticMode.PRE_TEST and scope == EvidenceScope.TEST:
            raise TestEvidenceAccessForbiddenError(
                f"Cannot collect TEST evidence in PRE_TEST mode: {metric_name}"
            )

        content_bytes = str(value).encode()
        content_hash_val = hashlib.sha256(content_bytes).hexdigest()[:12]

        record = EvidenceRecord(
            evidence_id=f"ev_{uuid.uuid4().hex[:8]}",
            source_type=source_type,
            source_id=source_id,
            scope=scope.value,
            metric_name=metric_name,
            value=value,
            content_hash=content_hash_val,
            collected_at=datetime.now(UTC).isoformat(),
        )
        self._records.append(record)
        return record

    def get_by_scope(self, scope: EvidenceScope) -> list[EvidenceRecord]:
        return [r for r in self._records if r.scope == scope.value]

    def get_all(self) -> list[EvidenceRecord]:
        return list(self._records)

    def to_dict_list(self) -> list[dict[str, Any]]:
        return [
            {
                "evidence_id": r.evidence_id,
                "source_type": r.source_type,
                "source_id": r.source_id,
                "scope": r.scope,
                "metric_name": r.metric_name,
                "value": r.value,
                "content_hash": r.content_hash,
                "collected_at": r.collected_at,
            }
            for r in self._records
        ]
