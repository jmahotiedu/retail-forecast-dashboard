"""Feature engineering for Rossmann retail data."""

from __future__ import annotations

import pandas as pd


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract date components from the Date column.

    Adds: DayOfWeek_feat, Month, Year, WeekOfYear, DayOfMonth.
    """
    df = df.copy()
    df["DayOfWeek_feat"] = df["Date"].dt.dayofweek
    df["Month"] = df["Date"].dt.month
    df["Year"] = df["Date"].dt.year
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["DayOfMonth"] = df["Date"].dt.day
    return df


def add_holiday_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create binary holiday indicator.

    Adds: IsHoliday (1 if StateHoliday is not '0' or SchoolHoliday is 1).
    """
    df = df.copy()
    state_holiday = df.get("StateHoliday", pd.Series(["0"] * len(df)))
    school_holiday = df.get("SchoolHoliday", pd.Series([0] * len(df)))
    df["IsHoliday"] = ((state_holiday != "0") | (school_holiday == 1)).astype(int)
    return df


def add_promo_duration(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate consecutive promo days per store.

    Adds: PromoDuration (count of consecutive promo days).
    """
    df = df.copy()
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

    promo_duration = []
    prev_store = None
    streak = 0

    for _, row in df.iterrows():
        if row["Store"] != prev_store:
            streak = 0
            prev_store = row["Store"]

        if row.get("Promo", 0) == 1:
            streak += 1
        else:
            streak = 0

        promo_duration.append(streak)

    df["PromoDuration"] = promo_duration
    return df


def add_lag_features(
    df: pd.DataFrame,
    lags: list[int] | None = None,
) -> pd.DataFrame:
    """Add lagged sales features per store.

    Adds: Sales_lag_7, Sales_lag_14, Sales_lag_28 (by default).
    First N rows per store will have NaN for lag N (no future leakage).
    """
    df = df.copy()
    if lags is None:
        lags = [7, 14, 28]

    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)
    for lag in lags:
        df[f"Sales_lag_{lag}"] = df.groupby("Store")["Sales"].shift(lag)

    return df


def add_rolling_features(
    df: pd.DataFrame,
    window: int = 7,
) -> pd.DataFrame:
    """Add rolling mean and std of sales per store.

    Adds: Sales_rolling_mean_{window}, Sales_rolling_std_{window}.
    """
    df = df.copy()
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

    grouped = df.groupby("Store")["Sales"]
    df[f"Sales_rolling_mean_{window}"] = grouped.transform(
        lambda x: x.shift(1).rolling(window=window, min_periods=1).mean()
    )
    df[f"Sales_rolling_std_{window}"] = grouped.transform(
        lambda x: x.shift(1).rolling(window=window, min_periods=1).std()
    )

    return df


def add_store_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Add store-level aggregate features.

    Adds: StoreAvgSales, StoreSalesRank.
    """
    df = df.copy()
    store_avg = df.groupby("Store")["Sales"].transform("mean")
    df["StoreAvgSales"] = store_avg

    # Rank stores by average sales (1 = highest)
    store_ranks = df.groupby("Store")["Sales"].mean().rank(ascending=False)
    df["StoreSalesRank"] = df["Store"].map(store_ranks)

    return df


def add_sales_per_customer(df: pd.DataFrame) -> pd.DataFrame:
    """Add sales per customer derived feature.

    Adds: SalesPerCustomer. Returns 0 where Customers is 0 or missing.
    """
    df = df.copy()
    if "Customers" in df.columns:
        customers = df["Customers"].replace(0, float("nan"))
        df["SalesPerCustomer"] = (df["Sales"] / customers).fillna(0)
    else:
        df["SalesPerCustomer"] = 0.0
    return df


def add_competition_open_months(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate months since competition opened.

    Adds: CompetitionOpenMonths. NaN if competition open date info missing.
    """
    df = df.copy()
    if "CompetitionOpenSinceMonth" in df.columns and "CompetitionOpenSinceYear" in df.columns:
        comp_open = pd.to_datetime(
            df["CompetitionOpenSinceYear"].astype("Int64").astype(str)
            + "-"
            + df["CompetitionOpenSinceMonth"].astype("Int64").astype(str)
            + "-01",
            errors="coerce",
        )
        df["CompetitionOpenMonths"] = (
            (df["Date"].dt.year - comp_open.dt.year) * 12
            + (df["Date"].dt.month - comp_open.dt.month)
        )
        df["CompetitionOpenMonths"] = df["CompetitionOpenMonths"].clip(lower=0)
    else:
        df["CompetitionOpenMonths"] = float("nan")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering steps.

    This is the main entry point for feature engineering.
    """
    df = add_date_features(df)
    df = add_holiday_features(df)
    df = add_promo_duration(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_store_aggregates(df)
    df = add_sales_per_customer(df)
    df = add_competition_open_months(df)
    return df
