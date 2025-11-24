"""Customer/Store segmentation via K-means clustering."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def build_store_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate store-level features for clustering.

    Args:
        df: Sales DataFrame with Store, Sales, Customers, Promo columns.

    Returns:
        DataFrame with one row per store and aggregated features.
    """
    agg_dict: dict[str, tuple[str, str]] = {
        "avg_sales": ("Sales", "mean"),
        "sales_std": ("Sales", "std"),
        "total_revenue": ("Sales", "sum"),
    }

    if "Customers" in df.columns:
        agg_dict["avg_customers"] = ("Customers", "mean")

    if "Promo" in df.columns:
        agg_dict["promo_rate"] = ("Promo", "mean")

    profiles = df.groupby("Store").agg(**agg_dict).reset_index()

    # Fill NaN std (stores with single observation) with 0
    profiles["sales_std"] = profiles["sales_std"].fillna(0)

    return profiles


def find_optimal_k(
    profiles: pd.DataFrame,
    k_range: range | None = None,
) -> int:
    """Find optimal number of clusters using silhouette analysis.

    Args:
        profiles: Store profiles DataFrame from build_store_profiles.
        k_range: Range of k values to evaluate. Defaults to range(2, 11).

    Returns:
        Optimal k value with highest silhouette score.
    """
    if k_range is None:
        k_range = range(2, 11)

    feature_cols = [c for c in profiles.columns if c != "Store"]
    scaler = StandardScaler()
    x = scaler.fit_transform(profiles[feature_cols])

    scores: dict[int, float] = {}
    for k in k_range:
        if k >= len(profiles):
            break
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(x)
        scores[k] = silhouette_score(x, labels)

    return max(scores, key=scores.get)


def segment_stores(
    profiles: pd.DataFrame,
    n_clusters: int | None = None,
) -> pd.DataFrame:
    """Assign stores to segments via K-means clustering.

    Args:
        profiles: Store profiles DataFrame from build_store_profiles.
        n_clusters: Number of clusters. If None, uses find_optimal_k.

    Returns:
        Profiles DataFrame with added 'Segment' column.
    """
    if n_clusters is None:
        n_clusters = find_optimal_k(profiles)

    feature_cols = [c for c in profiles.columns if c != "Store"]
    scaler = StandardScaler()
    x = scaler.fit_transform(profiles[feature_cols])

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    profiles = profiles.copy()
    profiles["Segment"] = km.fit_predict(x)

    return profiles


def plot_elbow(profiles: pd.DataFrame, k_range: range | None = None) -> go.Figure:
    """Plot elbow method with inertia and silhouette overlay.

    Args:
        profiles: Store profiles DataFrame.
        k_range: Range of k values. Defaults to range(2, 11).

    Returns:
        Plotly Figure with dual y-axes (inertia and silhouette).
    """
    if k_range is None:
        k_range = range(2, 11)

    feature_cols = [c for c in profiles.columns if c != "Store"]
    scaler = StandardScaler()
    x = scaler.fit_transform(profiles[feature_cols])

    inertias = []
    silhouettes = []
    ks = []
    for k in k_range:
        if k >= len(profiles):
            break
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(x)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(x, labels))
        ks.append(k)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ks, y=inertias, name="Inertia", mode="lines+markers",
        line={"color": "steelblue"},
    ))
    fig.add_trace(go.Scatter(
        x=ks, y=silhouettes, name="Silhouette Score", mode="lines+markers",
        line={"color": "tomato"},
        yaxis="y2",
    ))
    fig.update_layout(
        title="Elbow Method with Silhouette Overlay",
        xaxis_title="Number of Clusters (k)",
        yaxis={"title": {"text": "Inertia", "font": {"color": "steelblue"}}},
        yaxis2={
            "title": {"text": "Silhouette Score", "font": {"color": "tomato"}},
            "overlaying": "y",
            "side": "right",
        },
        template="plotly_white",
    )
    return fig


def plot_segments_pca(segmented: pd.DataFrame) -> go.Figure:
    """Plot 2D PCA scatter of stores colored by segment.

    Args:
        segmented: Store profiles DataFrame with Segment column.

    Returns:
        Plotly Figure.
    """
    feature_cols = [c for c in segmented.columns if c not in ("Store", "Segment")]
    scaler = StandardScaler()
    x = scaler.fit_transform(segmented[feature_cols])

    pca = PCA(n_components=2)
    coords = pca.fit_transform(x)

    plot_df = pd.DataFrame({
        "PC1": coords[:, 0],
        "PC2": coords[:, 1],
        "Segment": segmented["Segment"].astype(str),
        "Store": segmented["Store"],
    })

    fig = px.scatter(
        plot_df, x="PC1", y="PC2", color="Segment",
        hover_data=["Store"],
        title="Store Segments (PCA Projection)",
        labels={"PC1": f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
                "PC2": f"PC2 ({pca.explained_variance_ratio_[1]:.1%})"},
    )
    fig.update_layout(template="plotly_white")
    return fig


def plot_segment_profiles(segmented: pd.DataFrame) -> go.Figure:
    """Plot radar chart per segment showing normalized feature means.

    Args:
        segmented: Store profiles DataFrame with Segment column.

    Returns:
        Plotly Figure with radar traces per segment.
    """
    feature_cols = [c for c in segmented.columns if c not in ("Store", "Segment")]
    segment_means = segmented.groupby("Segment")[feature_cols].mean()

    # Normalize to 0-1 for radar chart
    mins = segment_means.min()
    maxs = segment_means.max()
    denom = maxs - mins
    denom = denom.replace(0, 1)
    normalized = (segment_means - mins) / denom

    fig = go.Figure()
    for seg in normalized.index:
        values = normalized.loc[seg].tolist()
        values.append(values[0])  # close the polygon
        categories = feature_cols + [feature_cols[0]]
        fig.add_trace(go.Scatterpolar(
            r=values, theta=categories, fill="toself",
            name=f"Segment {seg}",
        ))
    fig.update_layout(
        title="Segment Profiles (Radar Chart)",
        polar={"radialaxis": {"visible": True, "range": [0, 1]}},
        template="plotly_white",
    )
    return fig


def describe_segments(segmented: pd.DataFrame) -> pd.DataFrame:
    """Return summary statistics for each segment.

    Args:
        segmented: Store profiles DataFrame with Segment column.

    Returns:
        DataFrame with per-segment mean, std, and count.
    """
    feature_cols = [c for c in segmented.columns if c not in ("Store", "Segment")]
    stats = segmented.groupby("Segment").agg(
        count=("Store", "count"),
        **{f"{col}_mean": (col, "mean") for col in feature_cols},
        **{f"{col}_std": (col, "std") for col in feature_cols},
    ).round(2)
    stats = stats.fillna(0)
    return stats
