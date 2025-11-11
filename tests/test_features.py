"""Tests for feature engineering pipeline."""

from __future__ import annotations

import pandas as pd

from src.data.features import (
    add_competition_open_months,
    add_date_features,
    add_holiday_features,
    add_lag_features,
    add_promo_duration,
    add_rolling_features,
    add_sales_per_customer,
    add_store_aggregates,
    engineer_features,
)


class TestDateFeatures:
    def test_adds_expected_columns(self, cleaned_sales_df: pd.DataFrame) -> None:
        result = add_date_features(cleaned_sales_df)
        expected_cols = {"DayOfWeek_feat", "Month", "Year", "WeekOfYear", "DayOfMonth"}
        assert expected_cols.issubset(set(result.columns))

    def test_month_range(self, cleaned_sales_df: pd.DataFrame) -> None:
        result = add_date_features(cleaned_sales_df)
        assert result["Month"].between(1, 12).all()

    def test_day_of_week_range(self, cleaned_sales_df: pd.DataFrame) -> None:
        result = add_date_features(cleaned_sales_df)
        assert result["DayOfWeek_feat"].between(0, 6).all()


class TestHolidayFeatures:
    def test_adds_is_holiday(self, cleaned_sales_df: pd.DataFrame) -> None:
        result = add_holiday_features(cleaned_sales_df)
        assert "IsHoliday" in result.columns
        assert result["IsHoliday"].isin([0, 1]).all()


class TestPromoDuration:
    def test_adds_promo_duration(self, cleaned_sales_df: pd.DataFrame) -> None:
        result = add_promo_duration(cleaned_sales_df)
        assert "PromoDuration" in result.columns
        assert (result["PromoDuration"] >= 0).all()

    def test_resets_on_no_promo(self, cleaned_sales_df: pd.DataFrame) -> None:
        result = add_promo_duration(cleaned_sales_df)
        no_promo = result[result["Promo"] == 0]
        assert (no_promo["PromoDuration"] == 0).all()


class TestLagFeatures:
    def test_adds_lag_columns(self, cleaned_sales_df: pd.DataFrame) -> None:
        result = add_lag_features(cleaned_sales_df)
        assert "Sales_lag_7" in result.columns
        assert "Sales_lag_14" in result.columns
        assert "Sales_lag_28" in result.columns

    def test_custom_lags(self, cleaned_sales_df: pd.DataFrame) -> None:
        result = add_lag_features(cleaned_sales_df, lags=[3, 5])
        assert "Sales_lag_3" in result.columns
        assert "Sales_lag_5" in result.columns

    def test_first_rows_are_nan(self, cleaned_sales_df: pd.DataFrame) -> None:
        result = add_lag_features(cleaned_sales_df, lags=[7])
        for store in result["Store"].unique():
            store_data = result[result["Store"] == store]
            assert store_data["Sales_lag_7"].iloc[:7].isna().all()


class TestRollingFeatures:
    def test_adds_rolling_columns(self, cleaned_sales_df: pd.DataFrame) -> None:
        result = add_rolling_features(cleaned_sales_df, window=7)
        assert "Sales_rolling_mean_7" in result.columns
        assert "Sales_rolling_std_7" in result.columns


class TestStoreAggregates:
    def test_adds_store_avg_sales(self, cleaned_sales_df: pd.DataFrame) -> None:
        result = add_store_aggregates(cleaned_sales_df)
        assert "StoreAvgSales" in result.columns
        assert "StoreSalesRank" in result.columns

    def test_store_avg_matches(self, cleaned_sales_df: pd.DataFrame) -> None:
        result = add_store_aggregates(cleaned_sales_df)
        for store in result["Store"].unique():
            store_data = result[result["Store"] == store]
            expected_avg = cleaned_sales_df[cleaned_sales_df["Store"] == store]["Sales"].mean()
            assert abs(store_data["StoreAvgSales"].iloc[0] - expected_avg) < 0.01


class TestSalesPerCustomer:
    def test_adds_column(self, cleaned_sales_df: pd.DataFrame) -> None:
        result = add_sales_per_customer(cleaned_sales_df)
        assert "SalesPerCustomer" in result.columns

    def test_no_nan(self, cleaned_sales_df: pd.DataFrame) -> None:
        result = add_sales_per_customer(cleaned_sales_df)
        assert not result["SalesPerCustomer"].isna().any()

    def test_without_customers_column(self) -> None:
        df = pd.DataFrame({"Store": [1], "Sales": [100], "Date": pd.to_datetime(["2015-01-01"])})
        result = add_sales_per_customer(df)
        assert result["SalesPerCustomer"].iloc[0] == 0.0


class TestCompetitionOpenMonths:
    def test_without_competition_columns(self, cleaned_sales_df: pd.DataFrame) -> None:
        result = add_competition_open_months(cleaned_sales_df)
        assert "CompetitionOpenMonths" in result.columns

    def test_with_competition_columns(self) -> None:
        df = pd.DataFrame({
            "Store": [1],
            "Sales": [100],
            "Date": pd.to_datetime(["2015-06-15"]),
            "CompetitionOpenSinceMonth": [1],
            "CompetitionOpenSinceYear": [2015],
        })
        result = add_competition_open_months(df)
        assert result["CompetitionOpenMonths"].iloc[0] == 5


class TestEngineerFeatures:
    def test_all_features_added(self, cleaned_sales_df: pd.DataFrame) -> None:
        result = engineer_features(cleaned_sales_df)
        expected = {
            "DayOfWeek_feat",
            "Month",
            "Year",
            "IsHoliday",
            "PromoDuration",
            "Sales_lag_7",
            "Sales_rolling_mean_7",
            "StoreAvgSales",
            "SalesPerCustomer",
            "CompetitionOpenMonths",
        }
        assert expected.issubset(set(result.columns))

    def test_returns_copy(self, cleaned_sales_df: pd.DataFrame) -> None:
        original_cols = set(cleaned_sales_df.columns)
        engineer_features(cleaned_sales_df)
        assert set(cleaned_sales_df.columns) == original_cols
