"""Shared test fixtures with sample Rossmann data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_sales_df() -> pd.DataFrame:
    """Create a sample Rossmann-like sales DataFrame."""
    np.random.seed(42)
    dates = pd.date_range("2015-01-01", periods=60, freq="D")
    rows = []
    for store in [1, 2, 3]:
        for date in dates:
            is_sunday = date.dayofweek == 6
            open_flag = 0 if is_sunday else 1
            promo = int(np.random.random() < 0.4)
            sales = 0 if not open_flag else int(np.random.normal(5000, 1000))
            customers = 0 if not open_flag else int(np.random.normal(500, 100))
            rows.append(
                {
                    "Store": store,
                    "Date": date.strftime("%Y-%m-%d"),
                    "DayOfWeek": date.dayofweek + 1,
                    "Sales": max(0, sales),
                    "Customers": max(0, customers),
                    "Open": open_flag,
                    "Promo": promo,
                    "StateHoliday": "0",
                    "SchoolHoliday": 0,
                    "CompetitionDistance": np.random.choice([500, 1000, np.nan]),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def cleaned_sales_df(sample_sales_df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned version of the sample sales data."""
    from src.data.clean import clean_rossmann

    return clean_rossmann(sample_sales_df)


@pytest.fixture
def featured_sales_df(cleaned_sales_df: pd.DataFrame) -> pd.DataFrame:
    """Return sales data with engineered features."""
    from src.data.features import engineer_features

    return engineer_features(cleaned_sales_df)


@pytest.fixture
def store_profiles_df(cleaned_sales_df: pd.DataFrame) -> pd.DataFrame:
    """Return store profile DataFrame for segmentation tests."""
    from src.models.segmentation import build_store_profiles

    return build_store_profiles(cleaned_sales_df)
