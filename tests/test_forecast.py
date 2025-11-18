"""Tests for forecasting models and evaluation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.models.forecast import (
    NaiveForecaster,
    RandomForestForecaster,
    XGBoostForecaster,
    compare_models,
    evaluate_forecast,
    plot_forecast,
)


class TestEvaluateForecast:
    def test_perfect_prediction(self) -> None:
        y = pd.Series([100, 200, 300])
        result = evaluate_forecast(y, y)
        assert result["mae"] == 0.0
        assert result["rmse"] == 0.0
        assert result["mape"] == 0.0
        assert result["r2"] == 1.0

    def test_mae_calculation(self) -> None:
        y_true = pd.Series([100, 200, 300])
        y_pred = pd.Series([110, 190, 310])
        result = evaluate_forecast(y_true, y_pred)
        assert abs(result["mae"] - 10.0) < 0.01

    def test_rmse_calculation(self) -> None:
        y_true = pd.Series([100.0, 200.0])
        y_pred = pd.Series([110.0, 190.0])
        result = evaluate_forecast(y_true, y_pred)
        assert abs(result["rmse"] - 10.0) < 0.01

    def test_mape_calculation(self) -> None:
        y_true = pd.Series([100.0, 200.0])
        y_pred = pd.Series([110.0, 220.0])
        result = evaluate_forecast(y_true, y_pred)
        assert abs(result["mape"] - 10.0) < 0.01

    def test_handles_zero_in_true(self) -> None:
        y_true = pd.Series([0.0, 100.0])
        y_pred = pd.Series([10.0, 110.0])
        result = evaluate_forecast(y_true, y_pred)
        assert result["mape"] == pytest.approx(10.0, abs=0.01)

    def test_r2_reasonable(self) -> None:
        y_true = pd.Series([100, 200, 300, 400, 500])
        y_pred = pd.Series([110, 190, 310, 390, 510])
        result = evaluate_forecast(y_true, y_pred)
        assert result["r2"] > 0.99


class TestNaiveForecaster:
    def test_fit_and_predict(self, cleaned_sales_df: pd.DataFrame) -> None:
        model = NaiveForecaster()
        model.fit(cleaned_sales_df)
        preds = model.predict(cleaned_sales_df.head(10))
        assert len(preds) == 10
        assert (preds >= 0).all()

    def test_get_params(self, cleaned_sales_df: pd.DataFrame) -> None:
        model = NaiveForecaster()
        model.fit(cleaned_sales_df)
        params = model.get_params()
        assert params["model"] == "naive"
        assert params["n_stores"] > 0

    def test_unknown_store_uses_global_mean(self, cleaned_sales_df: pd.DataFrame) -> None:
        model = NaiveForecaster()
        model.fit(cleaned_sales_df)
        unknown = pd.DataFrame({"Store": [9999], "Date": [pd.Timestamp("2015-03-01")]})
        preds = model.predict(unknown)
        assert len(preds) == 1
        assert preds.iloc[0] > 0


class TestRandomForestForecaster:
    def test_fit_and_predict(self, featured_sales_df: pd.DataFrame) -> None:
        df = featured_sales_df.dropna()
        if len(df) < 10:
            pytest.skip("Not enough data after dropping NaN lags")

        train = df.iloc[:-5]
        test = df.iloc[-5:]

        model = RandomForestForecaster(n_estimators=10, random_state=42)
        model.fit(train)
        preds = model.predict(test)
        assert len(preds) == 5
        assert (preds >= 0).all()

    def test_get_params(self) -> None:
        model = RandomForestForecaster(n_estimators=50)
        params = model.get_params()
        assert params["model"] == "random_forest"
        assert params["n_estimators"] == 50

    def test_raises_if_not_fitted(self) -> None:
        model = RandomForestForecaster()
        horizon = pd.DataFrame({"Store": [1]})
        with pytest.raises(RuntimeError, match="not been fitted"):
            model.predict(horizon)


class TestXGBoostForecaster:
    def test_fit_and_predict(self, featured_sales_df: pd.DataFrame) -> None:
        df = featured_sales_df.dropna()
        if len(df) < 10:
            pytest.skip("Not enough data after dropping NaN lags")

        train = df.iloc[:-5]
        test = df.iloc[-5:]

        model = XGBoostForecaster(n_estimators=10, max_depth=3, random_state=42)
        model.fit(train)
        preds = model.predict(test)
        assert len(preds) == 5
        assert (preds >= 0).all()

    def test_get_params(self) -> None:
        model = XGBoostForecaster(n_estimators=50, max_depth=4)
        params = model.get_params()
        assert params["model"] == "xgboost"
        assert params["n_estimators"] == 50
        assert params["max_depth"] == 4

    def test_raises_if_not_fitted(self) -> None:
        model = XGBoostForecaster()
        horizon = pd.DataFrame({"Store": [1]})
        with pytest.raises(RuntimeError, match="not been fitted"):
            model.predict(horizon)


class TestCompareModels:
    def test_returns_sorted_dataframe(self, featured_sales_df: pd.DataFrame) -> None:
        df = featured_sales_df.dropna()
        if len(df) < 20:
            pytest.skip("Not enough data")
        train = df.iloc[:-5]
        test = df.iloc[-5:]
        models = {
            "Naive": NaiveForecaster(),
            "RF": RandomForestForecaster(n_estimators=10, random_state=42),
        }
        results = compare_models(train, test, models=models)
        assert "mae" in results.columns
        assert "mape" in results.columns
        assert len(results) == 2
        # Should be sorted by mape ascending
        assert results["mape"].iloc[0] <= results["mape"].iloc[1]


class TestPlotForecast:
    def test_returns_figure(self) -> None:
        actual = pd.Series([100, 200, 300])
        predicted = pd.Series([110, 190, 310])
        dates = pd.Series(pd.date_range("2015-01-01", periods=3))
        fig = plot_forecast(actual, predicted, dates)
        assert fig is not None
        assert len(fig.data) == 3  # actual, predicted, CI
