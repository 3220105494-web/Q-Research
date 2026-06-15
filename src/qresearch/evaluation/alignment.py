"""Align factor values with forward labels on instrument × datetime."""
import pandas as pd


def align(
    factor_df: pd.DataFrame,
    label_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join factor and label DataFrames on (instrument, datetime)."""
    factor_df = factor_df.sort_values(["instrument", "datetime"]).reset_index(drop=True)
    label_df = label_df.sort_values(["instrument", "datetime"]).reset_index(drop=True)

    factor_cols = {"instrument", "datetime", "factor_value"}
    if not factor_cols.issubset(factor_df.columns):
        raise ValueError(f"FactorDF missing columns: {factor_cols - set(factor_df.columns)}")

    merged = factor_df.merge(
        label_df[["instrument", "datetime", "forward_return", "label_valid", "invalid_reason"]],
        on=["instrument", "datetime"], how="outer", indicator=True,
    )
    merged["factor_valid"] = merged["factor_value"].notna()
    merged["label_valid"] = merged["label_valid"].fillna(False)
    merged["evaluation_valid"] = merged["factor_valid"] & merged["label_valid"]

    return merged
