"""Deterministic hashing for data and configurations."""

import hashlib
from pathlib import Path

import pandas as pd


def hash_dataframe(df: pd.DataFrame, sort_keys: list[str] | None = None) -> str:
    """Compute a stable hash of a DataFrame's content.

    Sorts by given keys before hashing. Does NOT include DataFrame
    memory layout, column order, or absolute paths.
    """
    if sort_keys:
        df = df.sort_values(sort_keys).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    # Hash row-by-row to avoid memory issues with large DataFrames
    h = hashlib.sha256()
    for col in sorted(df.columns):
        h.update(col.encode())
    for _, row in df.iterrows():
        h.update(str(row.to_dict()).encode())
    return h.hexdigest()[:16]


def hash_file(path: Path) -> str:
    """SHA256 hash of file contents."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def hash_strings(*args: str) -> str:
    """Hash concatenated strings."""
    h = hashlib.sha256()
    for s in args:
        h.update(s.encode())
    return h.hexdigest()[:16]
