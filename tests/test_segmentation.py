"""Tests for store segmentation."""

from __future__ import annotations

import pandas as pd

from src.models.segmentation import (
    build_store_profiles,
    describe_segments,
    find_optimal_k,
    plot_elbow,
    plot_segment_profiles,
    plot_segments_pca,
    segment_stores,
)


class TestBuildStoreProfiles:
    def test_returns_one_row_per_store(self, cleaned_sales_df: pd.DataFrame) -> None:
        profiles = build_store_profiles(cleaned_sales_df)
        n_stores = cleaned_sales_df["Store"].nunique()
        assert len(profiles) == n_stores

    def test_has_expected_columns(self, cleaned_sales_df: pd.DataFrame) -> None:
        profiles = build_store_profiles(cleaned_sales_df)
        assert "Store" in profiles.columns
        assert "avg_sales" in profiles.columns
        assert "sales_std" in profiles.columns
        assert "total_revenue" in profiles.columns

    def test_includes_customer_stats_if_available(self, cleaned_sales_df: pd.DataFrame) -> None:
        profiles = build_store_profiles(cleaned_sales_df)
        assert "avg_customers" in profiles.columns

    def test_no_nan_in_std(self, cleaned_sales_df: pd.DataFrame) -> None:
        profiles = build_store_profiles(cleaned_sales_df)
        assert not profiles["sales_std"].isna().any()


class TestFindOptimalK:
    def test_returns_int(self, store_profiles_df: pd.DataFrame) -> None:
        k = find_optimal_k(store_profiles_df, k_range=range(2, 4))
        assert isinstance(k, int)
        assert 2 <= k < 4

    def test_respects_k_range(self, store_profiles_df: pd.DataFrame) -> None:
        k = find_optimal_k(store_profiles_df, k_range=range(2, 3))
        assert k == 2


class TestSegmentStores:
    def test_assigns_segment_to_all_stores(self, store_profiles_df: pd.DataFrame) -> None:
        result = segment_stores(store_profiles_df, n_clusters=2)
        assert "Segment" in result.columns
        assert len(result) == len(store_profiles_df)
        assert not result["Segment"].isna().any()

    def test_correct_number_of_segments(self, store_profiles_df: pd.DataFrame) -> None:
        result = segment_stores(store_profiles_df, n_clusters=2)
        assert result["Segment"].nunique() == 2

    def test_auto_selects_k(self, store_profiles_df: pd.DataFrame) -> None:
        result = segment_stores(store_profiles_df)
        assert "Segment" in result.columns
        assert result["Segment"].nunique() >= 2


class TestPlotElbow:
    def test_returns_figure(self, store_profiles_df: pd.DataFrame) -> None:
        fig = plot_elbow(store_profiles_df, k_range=range(2, 4))
        assert fig is not None
        assert len(fig.data) == 2  # inertia + silhouette


class TestPlotSegmentsPca:
    def test_returns_figure(self, store_profiles_df: pd.DataFrame) -> None:
        segmented = segment_stores(store_profiles_df, n_clusters=2)
        fig = plot_segments_pca(segmented)
        assert fig is not None


class TestPlotSegmentProfiles:
    def test_returns_figure(self, store_profiles_df: pd.DataFrame) -> None:
        segmented = segment_stores(store_profiles_df, n_clusters=2)
        fig = plot_segment_profiles(segmented)
        assert fig is not None
        assert len(fig.data) == 2  # one trace per segment


class TestDescribeSegments:
    def test_returns_dataframe(self, store_profiles_df: pd.DataFrame) -> None:
        segmented = segment_stores(store_profiles_df, n_clusters=2)
        stats = describe_segments(segmented)
        assert isinstance(stats, pd.DataFrame)
        assert "count" in stats.columns
        assert len(stats) == 2
