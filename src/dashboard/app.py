"""Streamlit multi-page dashboard for Retail Sales Forecasting & Segmentation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Retail Forecast Dashboard",
    page_icon="📊",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600)
def load_sales_data() -> pd.DataFrame:
    """Load sales data. Tries S3 first, falls back to local sample."""
    try:
        import io
        import os

        import boto3

        bucket = os.getenv("S3_PROCESSED_BUCKET", "retail-processed-dev")
        key = "processed/rossmann/sales_clean.parquet"
        s3 = boto3.client("s3")
        buf = io.BytesIO()
        s3.download_fileobj(bucket, key, buf)
        buf.seek(0)
        return pd.read_parquet(buf)
    except Exception:
        return _generate_sample_data()


def _generate_sample_data() -> pd.DataFrame:
    """Generate sample sales data for development."""
    np.random.seed(42)
    dates = pd.date_range("2014-01-01", "2015-07-31", freq="D")
    stores = range(1, 21)
    rows = []
    for store in stores:
        base_sales = np.random.randint(3000, 10000)
        for date in dates:
            dow_effect = [0.8, 0.9, 1.0, 1.0, 1.1, 1.3, 0.0][date.dayofweek]
            if dow_effect == 0.0:
                continue
            month_effect = 1 + 0.1 * np.sin(2 * np.pi * date.month / 12)
            promo = int(np.random.random() < 0.4)
            promo_effect = 1.2 if promo else 1.0
            sales = int(
                base_sales * dow_effect * month_effect * promo_effect
                + np.random.normal(0, base_sales * 0.1)
            )
            customers = max(0, int(sales / np.random.uniform(8, 12)))
            rows.append(
                {
                    "Store": store,
                    "Date": date,
                    "Sales": max(0, sales),
                    "Customers": customers,
                    "Promo": promo,
                    "DayOfWeek": date.dayofweek + 1,
                    "StateHoliday": "0",
                    "SchoolHoliday": 0,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Forecasting", "Segmentation", "Data Explorer"],
)

df = load_sales_data()


# ---------------------------------------------------------------------------
# Page: Overview
# ---------------------------------------------------------------------------

def page_overview() -> None:
    st.title("Retail Sales Overview")

    # KPI metric cards
    total_sales = df["Sales"].sum()
    avg_daily = df.groupby("Date")["Sales"].sum().mean()
    n_stores = df["Store"].nunique()
    top_store = df.groupby("Store")["Sales"].sum().idxmax()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Sales", f"${total_sales:,.0f}")
    with col2:
        st.metric("Avg Daily Sales", f"${avg_daily:,.0f}")
    with col3:
        st.metric("Total Stores", f"{n_stores}")
    with col4:
        st.metric("Top Store", f"Store {top_store}")

    # Sales trend line chart with moving average
    st.subheader("Sales Trend Over Time")
    daily = df.groupby("Date")["Sales"].sum().reset_index()
    daily["MA_14"] = daily["Sales"].rolling(window=14, min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=daily["Date"], y=daily["Sales"], name="Daily Sales",
        mode="lines", line={"color": "steelblue", "width": 1},
        opacity=0.5,
    ))
    fig.add_trace(go.Scatter(
        x=daily["Date"], y=daily["MA_14"], name="14-day MA",
        mode="lines", line={"color": "tomato", "width": 2},
    ))
    fig.update_layout(
        xaxis_title="Date", yaxis_title="Sales ($)",
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Top stores bar chart
    st.subheader("Top 10 Stores by Average Sales")
    store_avg = df.groupby("Store")["Sales"].mean().sort_values(ascending=False).head(10)
    fig2 = px.bar(
        x=store_avg.index.astype(str), y=store_avg.values,
        labels={"x": "Store", "y": "Average Sales ($)"},
        title="Top 10 Stores",
    )
    fig2.update_layout(template="plotly_white")
    st.plotly_chart(fig2, use_container_width=True)

    # Sales by day of week
    st.subheader("Sales by Day of Week")
    if "DayOfWeek" in df.columns:
        dow = df.groupby("DayOfWeek")["Sales"].mean().reset_index()
        dow_names = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
        dow["Day"] = dow["DayOfWeek"].map(dow_names)
        fig3 = px.bar(dow, x="Day", y="Sales", title="Average Sales by Day of Week")
        fig3.update_layout(template="plotly_white")
        st.plotly_chart(fig3, use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Forecasting
# ---------------------------------------------------------------------------

def page_forecasting() -> None:
    st.title("Sales Forecasting")

    stores = sorted(df["Store"].unique())
    selected_store = st.sidebar.selectbox("Select Store", stores)

    store_data = df[df["Store"] == selected_store].sort_values("Date")

    st.subheader(f"Store {selected_store} -- Historical Sales")
    fig = px.line(store_data, x="Date", y="Sales",
                  title=f"Store {selected_store} Sales History")
    fig.update_layout(template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

    # Forecast with moving average + confidence interval
    st.subheader("Forecast (7-day Moving Average)")
    store_data = store_data.copy()
    store_data["Forecast"] = store_data["Sales"].rolling(window=7, min_periods=1).mean()
    rolling_std = store_data["Sales"].rolling(window=7, min_periods=1).std()
    store_data["Forecast_std"] = rolling_std.fillna(0)

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=store_data["Date"], y=store_data["Sales"], name="Actual",
        mode="lines", line={"color": "steelblue"},
    ))
    fig2.add_trace(go.Scatter(
        x=store_data["Date"], y=store_data["Forecast"],
        name="Forecast", mode="lines", line={"color": "tomato", "dash": "dash"},
    ))

    upper = store_data["Forecast"] + 1.96 * store_data["Forecast_std"]
    lower = (store_data["Forecast"] - 1.96 * store_data["Forecast_std"]).clip(lower=0)
    fig2.add_trace(go.Scatter(
        x=pd.concat([store_data["Date"], store_data["Date"].iloc[::-1]]),
        y=pd.concat([upper, lower.iloc[::-1]]),
        fill="toself", fillcolor="rgba(255,99,71,0.15)",
        line={"color": "rgba(255,255,255,0)"},
        name="95% CI",
    ))

    fig2.update_layout(
        title=f"Store {selected_store} -- Actual vs Forecast",
        xaxis_title="Date", yaxis_title="Sales ($)",
        template="plotly_white",
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Metrics
    valid = store_data.dropna(subset=["Forecast"])
    if len(valid) > 0:
        from sklearn.metrics import mean_absolute_error

        mae = mean_absolute_error(valid["Sales"], valid["Forecast"])
        rmse = np.sqrt(((valid["Sales"] - valid["Forecast"]) ** 2).mean())
        nonzero = valid[valid["Sales"] > 0]
        mape = (abs(nonzero["Sales"] - nonzero["Forecast"]) / nonzero["Sales"]).mean() * 100

        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            st.metric("MAE", f"${mae:,.0f}")
        with mc2:
            st.metric("RMSE", f"${rmse:,.0f}")
        with mc3:
            st.metric("MAPE", f"{mape:.1f}%")


# ---------------------------------------------------------------------------
# Page: Segmentation
# ---------------------------------------------------------------------------

def page_segmentation() -> None:
    st.title("Store Segmentation")

    from src.models.segmentation import (
        build_store_profiles,
        describe_segments,
        plot_segment_profiles,
        plot_segments_pca,
        segment_stores,
    )

    profiles = build_store_profiles(df)
    n_clusters = st.sidebar.slider("Number of Segments", 2, 8, 4)
    segmented = segment_stores(profiles, n_clusters=n_clusters)

    # PCA scatter plot
    st.subheader("Store Segments (PCA Projection)")
    pca_fig = plot_segments_pca(segmented)
    st.plotly_chart(pca_fig, use_container_width=True)

    # Segment profile cards
    st.subheader("Segment Profiles")
    radar_fig = plot_segment_profiles(segmented)
    st.plotly_chart(radar_fig, use_container_width=True)

    # Segment stats table
    st.subheader("Segment Statistics")
    stats = describe_segments(segmented)
    st.dataframe(stats, use_container_width=True)

    # Filter by segment
    st.subheader("Filter Stores by Segment")
    selected_seg = st.selectbox("Select Segment", sorted(segmented["Segment"].unique()))
    seg_stores = segmented[segmented["Segment"] == selected_seg]
    st.dataframe(seg_stores, use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Data Explorer
# ---------------------------------------------------------------------------

def page_data_explorer() -> None:
    st.title("Data Explorer")

    st.subheader("Filter Data")
    col1, col2 = st.columns(2)

    with col1:
        stores = sorted(df["Store"].unique())
        selected_stores = st.multiselect("Select Stores", stores, default=stores[:5])

    with col2:
        columns = df.columns.tolist()
        selected_columns = st.multiselect("Select Columns", columns, default=columns)

    if "Date" in df.columns:
        min_date = df["Date"].min().date()
        max_date = df["Date"].max().date()
        date_range = st.date_input(
            "Date Range", value=(min_date, max_date),
            min_value=min_date, max_value=max_date,
        )
    else:
        date_range = None

    filtered = df[df["Store"].isin(selected_stores)]
    if date_range and len(date_range) == 2:
        filtered = filtered[
            (filtered["Date"].dt.date >= date_range[0])
            & (filtered["Date"].dt.date <= date_range[1])
        ]

    if selected_columns:
        display_cols = [c for c in selected_columns if c in filtered.columns]
        filtered = filtered[display_cols]

    st.subheader(f"Showing {len(filtered):,} rows")
    st.dataframe(filtered.head(1000), use_container_width=True)

    st.download_button(
        label="Download filtered data as CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_sales_data.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

if page == "Overview":
    page_overview()
elif page == "Forecasting":
    page_forecasting()
elif page == "Segmentation":
    page_segmentation()
elif page == "Data Explorer":
    page_data_explorer()
