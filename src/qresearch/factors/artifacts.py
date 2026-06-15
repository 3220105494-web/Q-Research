"""Factor artifact — persist factorization results as Parquet with metadata."""

import json
import shutil
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd

ARTIFACT_DIR = Path("data/artifacts")


class FactorArtifact:
    """Immutable record of a factor evaluation."""

    def __init__(
        self,
        factor_hash: str,
        dataset_id: str,
        expression: str,
        canonical: str,
        df: pd.DataFrame,
        warnings: list[str] | None = None,
    ):
        self.factor_hash = factor_hash
        self.dataset_id = dataset_id
        self.expression = expression
        self.canonical = canonical
        self._df = df
        self.warnings = warnings or []
        self.created_at = datetime.now()

    @property
    def row_count(self) -> int:
        return len(self._df)

    @property
    def valid_count(self) -> int:
        return int(self._df["factor_value"].notna().sum())

    @property
    def coverage(self) -> float:
        return self.valid_count / max(self.row_count, 1)

    def save(self, path: Path | None = None) -> Path:
        """Save artifact with atomic write."""
        dest = path or (ARTIFACT_DIR / f"{self.factor_hash}.parquet")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(mkdtemp(dir=ARTIFACT_DIR)) / "tmp.parquet"
        try:
            self._df.to_parquet(tmp, index=False)
            meta = {"factor_hash": self.factor_hash, "dataset_id": self.dataset_id,
                    "expression": self.expression, "canonical": self.canonical,
                    "row_count": self.row_count, "valid_count": self.valid_count,
                    "coverage": round(self.coverage, 4), "warnings": self.warnings,
                    "created_at": self.created_at.isoformat()}
            meta_path = dest.parent / f"{self.factor_hash}.meta.json"
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            shutil.move(str(tmp), str(dest))
            return dest
        finally:
            if tmp.parent.exists():
                shutil.rmtree(tmp.parent, ignore_errors=True)
