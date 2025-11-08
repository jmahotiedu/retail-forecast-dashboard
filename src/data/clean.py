"""Clean and validate raw Rossmann retail data."""
from __future__ import annotations

import pandas as pd

EXPECTED_COLUMNS = ["Store", "Date", "Sales", "Open"]


def validate_schema(df: pd.DataFrame, required_columns: list[str] | None = None) -> list[str]:
    """Check that expected columns exist in the DataFrame.

    Args:
        df: Input DataFrame.
        required_columns: Columns that must be present.
            Defaults to EXPECTED_COLUMNS.

    Returns:
        List of missing column names (empty if all present).
    """
    if required_columns is None:
        required_columns = EXPECTED_COLUMNS
    return [c for c in required_columns if c not in df.columns]


def clean_rossmann(df: pd.DataFrame) -> pd.DataFrame:
    """Clean Rossmann store sales data.

    Steps:
        1. Parse Date column to datetime
        2. Sort by Store and Date
        3. Fill missing CompetitionDistance with median
        4. Remove rows where store is closed (Open == 0)
        5. Validate no negative sales
        6. Drop redundant Open column

    Args:
        df: Raw Rossmann DataFrame with columns including
            Date, Store, Open, Sales, CompetitionDistance.

    Returns:
        Cleaned DataFrame.

    Raises:
        ValueError: If negative sales values are found after cleaning.
    """
    df = df.copy()

    # Parse dates
    df["Date"] = pd.to_datetime(df["Date"])

    # Sort for consistent ordering
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

    # Fill missing CompetitionDistance with median
    if "CompetitionDistance" in df.columns:
        median_dist = df["CompetitionDistance"].median()
        df["CompetitionDistance"] = df["CompetitionDistance"].fillna(median_dist)

    # Remove closed-store rows
    if "Open" in df.columns:
        df = df[df["Open"] == 1].drop(columns=["Open"])

    # Validate no negative sales
    if (df["Sales"] < 0).any():
        raise ValueError("Negative sales values found in dataset")

    df = df.reset_index(drop=True)
    return df


def merge_store_info(sales_df: pd.DataFrame, store_df: pd.DataFrame) -> pd.DataFrame:
    """Merge sales data with store metadata.

    Args:
        sales_df: Cleaned sales DataFrame.
        store_df: Store information DataFrame.

    Returns:
        Merged DataFrame.
    """
    return sales_df.merge(store_df, on="Store", how="left")


def generate_cleaning_report(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> dict:
    """Generate a report comparing raw and cleaned DataFrames.

    Args:
        raw_df: Original raw DataFrame.
        cleaned_df: Cleaned DataFrame after processing.

    Returns:
        Dictionary with cleaning statistics.
    """
    raw_nulls = int(raw_df.isna().sum().sum())
    cleaned_nulls = int(cleaned_df.isna().sum().sum())

    raw_null_pct_by_col = {}
    for col in raw_df.columns:
        n = int(raw_df[col].isna().sum())
        if n > 0:
            raw_null_pct_by_col[col] = round(n / len(raw_df) * 100, 2)

    return {
        "rows_before": len(raw_df),
        "rows_after": len(cleaned_df),
        "rows_removed": len(raw_df) - len(cleaned_df),
        "columns_before": len(raw_df.columns),
        "columns_after": len(cleaned_df.columns),
        "nulls_before": raw_nulls,
        "nulls_after": cleaned_nulls,
        "nulls_removed": raw_nulls - cleaned_nulls,
        "null_pct_by_column": raw_null_pct_by_col,
        "duplicate_rows_in_raw": int(raw_df.duplicated().sum()),
    }
