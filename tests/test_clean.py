"""Tests for data cleaning pipeline."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.clean import clean_rossmann, generate_cleaning_report, validate_schema


class TestValidateSchema:
    def test_all_columns_present(self, sample_sales_df: pd.DataFrame) -> None:
        missing = validate_schema(sample_sales_df)
        assert missing == []

    def test_missing_columns_detected(self) -> None:
        df = pd.DataFrame({"Store": [1], "Date": ["2015-01-01"]})
        missing = validate_schema(df)
        assert "Sales" in missing
        assert "Open" in missing

    def test_custom_required_columns(self, sample_sales_df: pd.DataFrame) -> None:
        missing = validate_schema(sample_sales_df, required_columns=["Store", "Nonexistent"])
        assert missing == ["Nonexistent"]


class TestCleanRossmann:
    def test_removes_closed_stores(self, sample_sales_df: pd.DataFrame) -> None:
        result = clean_rossmann(sample_sales_df)
        assert "Open" not in result.columns

    def test_fills_missing_competition_distance(self, sample_sales_df: pd.DataFrame) -> None:
        assert sample_sales_df["CompetitionDistance"].isna().any()
        result = clean_rossmann(sample_sales_df)
        assert not result["CompetitionDistance"].isna().any()

    def test_parses_dates(self, sample_sales_df: pd.DataFrame) -> None:
        result = clean_rossmann(sample_sales_df)
        assert pd.api.types.is_datetime64_any_dtype(result["Date"])

    def test_sorts_by_store_and_date(self, sample_sales_df: pd.DataFrame) -> None:
        result = clean_rossmann(sample_sales_df)
        for store in result["Store"].unique():
            store_dates = result[result["Store"] == store]["Date"]
            assert store_dates.is_monotonic_increasing

    def test_no_negative_sales(self, sample_sales_df: pd.DataFrame) -> None:
        result = clean_rossmann(sample_sales_df)
        assert (result["Sales"] >= 0).all()

    def test_raises_on_negative_sales(self) -> None:
        df = pd.DataFrame(
            {
                "Store": [1, 1],
                "Date": ["2015-01-01", "2015-01-02"],
                "Sales": [100, -50],
                "Open": [1, 1],
            }
        )
        with pytest.raises(ValueError, match="Negative sales"):
            clean_rossmann(df)

    def test_returns_copy(self, sample_sales_df: pd.DataFrame) -> None:
        original_shape = sample_sales_df.shape
        clean_rossmann(sample_sales_df)
        assert sample_sales_df.shape == original_shape

    def test_handles_all_closed(self) -> None:
        df = pd.DataFrame(
            {
                "Store": [1, 1],
                "Date": ["2015-01-01", "2015-01-02"],
                "Sales": [0, 0],
                "Open": [0, 0],
            }
        )
        result = clean_rossmann(df)
        assert len(result) == 0


class TestGenerateCleaningReport:
    def test_report_structure(self, sample_sales_df: pd.DataFrame) -> None:
        cleaned = clean_rossmann(sample_sales_df)
        report = generate_cleaning_report(sample_sales_df, cleaned)
        assert "rows_before" in report
        assert "rows_after" in report
        assert "rows_removed" in report
        assert "nulls_before" in report
        assert "nulls_after" in report
        assert "null_pct_by_column" in report
        assert "duplicate_rows_in_raw" in report

    def test_row_counts_consistent(self, sample_sales_df: pd.DataFrame) -> None:
        cleaned = clean_rossmann(sample_sales_df)
        report = generate_cleaning_report(sample_sales_df, cleaned)
        assert report["rows_before"] == len(sample_sales_df)
        assert report["rows_after"] == len(cleaned)
        assert report["rows_removed"] == report["rows_before"] - report["rows_after"]

    def test_nulls_decreased(self, sample_sales_df: pd.DataFrame) -> None:
        cleaned = clean_rossmann(sample_sales_df)
        report = generate_cleaning_report(sample_sales_df, cleaned)
        assert report["nulls_after"] <= report["nulls_before"]
