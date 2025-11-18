"""Time-series forecasting models for retail sales."""

from __future__ import annotations

import io
from abc import ABC, abstractmethod

import boto3
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class Forecaster(ABC):
    """Abstract base class for forecasting models."""

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> Forecaster:
        """Fit the model on training data."""
        ...

    @abstractmethod
    def predict(self, horizon: pd.DataFrame) -> pd.Series:
        """Generate predictions for the given horizon."""
        ...

    @abstractmethod
    def get_params(self) -> dict:
        """Return model parameters as a dictionary."""
        ...


class NaiveForecaster(Forecaster):
    """Naive forecaster: predicts last-week-same-day value per store."""

    def __init__(self) -> None:
        self._last_week: dict[tuple[int, int], float] = {}
        self._last_values: dict[int, float] = {}

    def fit(self, train: pd.DataFrame) -> NaiveForecaster:
        train = train.copy()
        train["_dow"] = pd.to_datetime(train["Date"]).dt.dayofweek

        # Get last week of training data per store for same-day logic
        max_date = train["Date"].max()
        last_week = train[train["Date"] > max_date - pd.Timedelta(days=7)]
        for _, row in last_week.iterrows():
            self._last_week[(int(row["Store"]), int(row["_dow"]))] = float(row["Sales"])

        # Fallback: last observed value per store
        last_rows = train.sort_values("Date").groupby("Store").last()
        self._last_values = last_rows["Sales"].to_dict()
        return self

    def predict(self, horizon: pd.DataFrame) -> pd.Series:
        global_mean = np.mean(list(self._last_values.values())) if self._last_values else 0.0
        horizon = horizon.copy()
        horizon["_dow"] = pd.to_datetime(horizon["Date"]).dt.dayofweek

        preds = []
        for _, row in horizon.iterrows():
            key = (int(row["Store"]), int(row["_dow"]))
            if key in self._last_week:
                preds.append(self._last_week[key])
            else:
                preds.append(self._last_values.get(int(row["Store"]), global_mean))
        return pd.Series(preds, index=horizon.index, name="predicted_sales")

    def get_params(self) -> dict:
        return {"model": "naive", "n_stores": len(self._last_values)}


class ProphetForecaster(Forecaster):
    """Facebook Prophet forecaster with holiday and promo regressors."""

    def __init__(self, **prophet_kwargs) -> None:
        self._prophet_kwargs = prophet_kwargs
        self._model = None

    def fit(self, train: pd.DataFrame) -> ProphetForecaster:
        from prophet import Prophet

        prophet_df = train[["Date", "Sales"]].rename(columns={"Date": "ds", "Sales": "y"})
        self._model = Prophet(**self._prophet_kwargs)

        if "Promo" in train.columns:
            self._model.add_regressor("promo")
            prophet_df = prophet_df.copy()
            prophet_df["promo"] = train["Promo"].values

        if "IsHoliday" in train.columns:
            self._model.add_regressor("is_holiday")
            prophet_df = prophet_df.copy()
            prophet_df["is_holiday"] = train["IsHoliday"].values

        self._model.fit(prophet_df)
        return self

    def predict(self, horizon: pd.DataFrame) -> pd.Series:
        if self._model is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")

        future = horizon[["Date"]].rename(columns={"Date": "ds"})
        if "Promo" in horizon.columns:
            future = future.copy()
            future["promo"] = horizon["Promo"].values
        if "IsHoliday" in horizon.columns:
            future = future.copy()
            future["is_holiday"] = horizon["IsHoliday"].values

        forecast = self._model.predict(future)
        return forecast["yhat"].clip(lower=0).rename("predicted_sales")

    def get_params(self) -> dict:
        return {"model": "prophet", **self._prophet_kwargs}


class RandomForestForecaster(Forecaster):
    """Random Forest forecaster using engineered features with time-series split."""

    FEATURE_COLS = [
        "DayOfWeek_feat",
        "Month",
        "Year",
        "Promo",
        "Sales_lag_7",
        "Sales_lag_14",
        "Sales_lag_28",
        "Sales_rolling_mean_7",
        "Sales_rolling_std_7",
        "StoreAvgSales",
    ]

    def __init__(self, n_estimators: int = 100, random_state: int = 42, **rf_kwargs) -> None:
        self._n_estimators = n_estimators
        self._random_state = random_state
        self._rf_kwargs = rf_kwargs
        self._model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            **rf_kwargs,
        )
        self._feature_cols: list[str] = []

    def fit(self, train: pd.DataFrame) -> RandomForestForecaster:
        available = [c for c in self.FEATURE_COLS if c in train.columns]
        self._feature_cols = available

        # Use time-sorted data; drop rows with NaN in features (from lag)
        train_sorted = train.sort_values("Date") if "Date" in train.columns else train
        train_clean = train_sorted.dropna(subset=available + ["Sales"])
        x = train_clean[available]
        y = train_clean["Sales"]
        self._model.fit(x, y)
        return self

    def predict(self, horizon: pd.DataFrame) -> pd.Series:
        if not self._feature_cols:
            raise RuntimeError("Model has not been fitted. Call fit() first.")

        x = horizon[self._feature_cols].fillna(0)
        preds = self._model.predict(x)
        return pd.Series(np.clip(preds, 0, None), index=horizon.index, name="predicted_sales")

    def get_params(self) -> dict:
        return {
            "model": "random_forest",
            "n_estimators": self._n_estimators,
            "random_state": self._random_state,
            "features": self._feature_cols,
            **self._rf_kwargs,
        }


class XGBoostForecaster(Forecaster):
    """XGBoost forecaster using engineered features."""

    FEATURE_COLS = RandomForestForecaster.FEATURE_COLS

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        random_state: int = 42,
        **xgb_kwargs,
    ) -> None:
        self._n_estimators = n_estimators
        self._max_depth = max_depth
        self._learning_rate = learning_rate
        self._random_state = random_state
        self._xgb_kwargs = xgb_kwargs
        self._model = None
        self._feature_cols: list[str] = []

    def fit(self, train: pd.DataFrame) -> XGBoostForecaster:
        from xgboost import XGBRegressor

        available = [c for c in self.FEATURE_COLS if c in train.columns]
        self._feature_cols = available

        train_sorted = train.sort_values("Date") if "Date" in train.columns else train
        train_clean = train_sorted.dropna(subset=available + ["Sales"])
        x = train_clean[available]
        y = train_clean["Sales"]

        self._model = XGBRegressor(
            n_estimators=self._n_estimators,
            max_depth=self._max_depth,
            learning_rate=self._learning_rate,
            random_state=self._random_state,
            **self._xgb_kwargs,
        )
        self._model.fit(x, y)
        return self

    def predict(self, horizon: pd.DataFrame) -> pd.Series:
        if self._model is None or not self._feature_cols:
            raise RuntimeError("Model has not been fitted. Call fit() first.")

        x = horizon[self._feature_cols].fillna(0)
        preds = self._model.predict(x)
        return pd.Series(np.clip(preds, 0, None), index=horizon.index, name="predicted_sales")

    def get_params(self) -> dict:
        return {
            "model": "xgboost",
            "n_estimators": self._n_estimators,
            "max_depth": self._max_depth,
            "learning_rate": self._learning_rate,
            "random_state": self._random_state,
            "features": self._feature_cols,
            **self._xgb_kwargs,
        }


def evaluate_forecast(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """Evaluate forecast performance with multiple metrics.

    Returns:
        Dictionary with MAE, RMSE, MAPE, and R-squared.
    """
    y_true_arr = np.array(y_true, dtype=float)
    y_pred_arr = np.array(y_pred, dtype=float)

    # Avoid division by zero in MAPE
    nonzero_mask = y_true_arr != 0
    if nonzero_mask.sum() > 0:
        diff = np.abs(
            (y_true_arr[nonzero_mask] - y_pred_arr[nonzero_mask])
            / y_true_arr[nonzero_mask]
        )
        mape = float(np.mean(diff) * 100)
    else:
        mape = float("inf")

    return {
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "rmse": float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))),
        "mape": mape,
        "r2": float(r2_score(y_true_arr, y_pred_arr)),
    }


def compare_models(
    train: pd.DataFrame,
    test: pd.DataFrame,
    models: dict[str, Forecaster] | None = None,
) -> pd.DataFrame:
    """Train multiple models, evaluate each, and return sorted results.

    Args:
        train: Training DataFrame with Sales and feature columns.
        test: Test DataFrame with Sales and feature columns.
        models: Dict mapping model name to Forecaster instance.
            If None, uses default set (Naive, RandomForest, XGBoost).

    Returns:
        DataFrame with model metrics, sorted by MAPE ascending.
    """
    if models is None:
        models = {
            "Naive": NaiveForecaster(),
            "RandomForest": RandomForestForecaster(n_estimators=100),
            "XGBoost": XGBoostForecaster(n_estimators=200),
        }

    results = []
    for name, model in models.items():
        model.fit(train)
        preds = model.predict(test)
        metrics = evaluate_forecast(test["Sales"], preds)
        metrics["model"] = name
        results.append(metrics)

    results_df = pd.DataFrame(results).set_index("model")
    return results_df.sort_values("mape")


def plot_forecast(
    actual: pd.Series,
    predicted: pd.Series,
    dates: pd.Series,
    title: str = "Actual vs Predicted Sales",
    ci_width: float | None = None,
) -> go.Figure:
    """Plot actual vs predicted values with optional confidence interval.

    Args:
        actual: True sales values.
        predicted: Predicted sales values.
        dates: Date values for x-axis.
        title: Chart title.
        ci_width: Width of confidence interval band (as fraction of predicted).
            If None, uses residual std.

    Returns:
        Plotly Figure object.
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=dates, y=actual, name="Actual", mode="lines",
        line={"color": "steelblue"},
    ))
    fig.add_trace(go.Scatter(
        x=dates, y=predicted, name="Predicted", mode="lines",
        line={"color": "tomato", "dash": "dash"},
    ))

    # Confidence interval
    if ci_width is None:
        residual_std = float(np.std(np.array(actual) - np.array(predicted)))
        ci_width_val = 1.96 * residual_std
    else:
        ci_width_val = ci_width * np.array(predicted)

    upper = np.array(predicted) + ci_width_val
    lower = np.clip(np.array(predicted) - ci_width_val, 0, None)

    fig.add_trace(go.Scatter(
        x=pd.concat([dates, dates.iloc[::-1]]),
        y=np.concatenate([upper, lower[::-1]]),
        fill="toself",
        fillcolor="rgba(255,99,71,0.15)",
        line={"color": "rgba(255,255,255,0)"},
        showlegend=True,
        name="95% CI",
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Sales ($)",
        template="plotly_white",
    )
    return fig


def save_model_to_s3(model: Forecaster, bucket: str, key: str) -> None:
    """Serialize and upload a model to S3."""
    buf = io.BytesIO()
    joblib.dump(model, buf)
    buf.seek(0)
    boto3.client("s3").upload_fileobj(buf, bucket, key)


def load_model_from_s3(bucket: str, key: str) -> Forecaster:
    """Download and deserialize a model from S3."""
    buf = io.BytesIO()
    boto3.client("s3").download_fileobj(bucket, key, buf)
    buf.seek(0)
    return joblib.load(buf)
