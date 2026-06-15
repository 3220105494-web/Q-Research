"""Data quality checks — produces DataQualityReport."""

from datetime import datetime
from enum import StrEnum

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from qresearch.data.schemas import PRIMARY_KEY


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    BLOCKING = "blocking"


class DataQualityIssue(BaseModel):
    code: str
    severity: Severity
    field: str | None = None
    instrument: str | None = None
    event_time: datetime | None = None
    message: str
    evidence: dict[str, object] = Field(default_factory=dict)


class DataQualityReport(BaseModel):
    dataset_id: str = "unknown"
    passes: bool = False
    total_rows: int = 0
    instrument_count: int = 0
    date_count: int = 0
    start_date: str | None = None
    end_date: str | None = None
    field_coverage: dict[str, float] = Field(default_factory=dict)
    issues: list[DataQualityIssue] = Field(default_factory=list)
    checked_at: datetime = Field(default_factory=datetime.now)

    @property
    def blocking_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == Severity.BLOCKING)

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == Severity.ERROR)

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == Severity.WARNING)


def check_schema(df: pd.DataFrame, required_columns: list[str]) -> list[DataQualityIssue]:
    issues = []
    missing = [c for c in required_columns if c not in df.columns]
    for c in missing:
        issues.append(DataQualityIssue(
            code="MISSING_COLUMN", severity=Severity.BLOCKING, field=c,
            message=f"Required column '{c}' is missing",
        ))
    return issues


def check_primary_key(df: pd.DataFrame) -> list[DataQualityIssue]:
    issues = []
    pk_cols = [c for c in PRIMARY_KEY if c in df.columns]
    if len(pk_cols) < 2:
        return issues
    dup = df.duplicated(subset=pk_cols, keep=False)
    if dup.any():
        n_dup = dup.sum()
        issues.append(DataQualityIssue(
            code="DUPLICATE_KEY", severity=Severity.BLOCKING,
            message=f"Found {n_dup} duplicate primary key rows",
            evidence={"count": int(n_dup)},
        ))
    return issues


def check_ohlc(df: pd.DataFrame) -> list[DataQualityIssue]:
    issues = []
    for col in ["open_raw", "high_raw", "low_raw", "close_raw", "preclose_raw"]:
        if col not in df.columns:
            continue
        neg = (df[col] <= 0).sum()
        if neg > 0:
            issues.append(DataQualityIssue(
                code="NEGATIVE_PRICE", severity=Severity.BLOCKING, field=col,
                message=f"{neg} rows have {col} <= 0",
                evidence={"count": int(neg)},
            ))
    if all(c in df.columns for c in ["high_raw", "low_raw"]):
        invalid = (df["high_raw"] < df["low_raw"]).sum()
        if invalid > 0:
            issues.append(DataQualityIssue(
                code="HIGH_LT_LOW", severity=Severity.BLOCKING,
                message=f"{invalid} rows have high < low",
                evidence={"count": int(invalid)},
            ))
    return issues


def check_volume(df: pd.DataFrame) -> list[DataQualityIssue]:
    issues = []
    for col in ["volume", "amount"]:
        if col not in df.columns:
            continue
        neg = (df[col] < 0).sum()
        if neg > 0:
            issues.append(DataQualityIssue(
                code="NEGATIVE_VOLUME", severity=Severity.BLOCKING, field=col,
                message=f"{neg} rows have negative {col}",
                evidence={"count": int(neg)},
            ))
    return issues


def check_coverage(df: pd.DataFrame) -> list[DataQualityIssue]:
    issues = []
    for col in df.columns:
        if col in PRIMARY_KEY + ["market", "frequency", "source"]:
            continue
        null_pct = df[col].isna().mean()
        if null_pct > 0.5:
            issues.append(DataQualityIssue(
                code="LOW_COVERAGE", severity=Severity.WARNING, field=col,
                message=f"Column '{col}' is {null_pct:.1%} missing",
                evidence={"missing_pct": round(float(null_pct), 4)},
            ))
    return issues


def run_all_checks(
    df: pd.DataFrame,
    required_columns: list[str],
    min_coverage: float = 0.80,
) -> DataQualityReport:
    """Run all quality checks and produce a report."""
    issues = []
    issues.extend(check_schema(df, required_columns))
    issues.extend(check_primary_key(df))
    issues.extend(check_ohlc(df))
    issues.extend(check_volume(df))
    issues.extend(check_coverage(df))

    has_blocking = any(i.severity == Severity.BLOCKING for i in issues)

    # Compute coverage
    coverage = {}
    for col in df.columns:
        if col not in PRIMARY_KEY:
            coverage[col] = round(float(1.0 - df[col].isna().mean()), 4)

    overall_coverage = np.mean(list(coverage.values())) if coverage else 0.0

    return DataQualityReport(
        passes=(not has_blocking and overall_coverage >= min_coverage),
        total_rows=len(df),
        instrument_count=df["instrument"].nunique() if "instrument" in df.columns else 0,
        date_count=df["datetime"].nunique() if "datetime" in df.columns else 0,
        start_date=str(df["datetime"].min())[:10] if "datetime" in df.columns else None,
        end_date=str(df["datetime"].max())[:10] if "datetime" in df.columns else None,
        field_coverage=coverage,
        issues=issues,
    )
