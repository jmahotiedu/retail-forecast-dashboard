"""FastAPI model-serving endpoint for retail sales forecasting."""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(
    title="Retail Forecast API",
    description="Predict daily store sales using trained forecasting models.",
    version="0.1.0",
)


class PredictionRequest(BaseModel):
    """Request body for sales prediction."""

    store_id: int
    date: str
    promo: bool = False


class PredictionResponse(BaseModel):
    """Response body for sales prediction."""

    store_id: int
    date: str
    predicted_sales: float


class HealthResponse(BaseModel):
    """Response body for health check."""

    status: str
    model_loaded: bool
    model_type: str | None = None


class SegmentResponse(BaseModel):
    """Response body for segment assignments."""

    store_id: int
    segment: int


@lru_cache(maxsize=1)
def _load_model():
    """Load the forecasting model from S3 (cached).

    Returns None if model is not available (e.g., during development).
    """
    bucket = os.getenv("S3_MODELS_BUCKET", "retail-models-dev")
    key = os.getenv("MODEL_S3_KEY", "models/forecast/best_model.joblib")
    try:
        from src.models.forecast import load_model_from_s3

        return load_model_from_s3(bucket, key)
    except Exception:
        return None


def _generate_sample_data() -> pd.DataFrame:
    """Generate minimal sample data for segment computation."""
    np.random.seed(42)
    dates = pd.date_range("2015-01-01", periods=30, freq="D")
    rows = []
    for store in range(1, 11):
        base = np.random.randint(3000, 10000)
        for date in dates:
            if date.dayofweek == 6:
                continue
            rows.append({
                "Store": store,
                "Sales": max(0, int(np.random.normal(base, base * 0.1))),
                "Customers": max(0, int(np.random.normal(base / 10, base * 0.01))),
                "Promo": int(np.random.random() < 0.4),
            })
    return pd.DataFrame(rows)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Health check endpoint."""
    model = _load_model()
    model_type = None
    if model is not None:
        model_type = type(model).__name__
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        model_type=model_type,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest) -> PredictionResponse:
    """Generate a sales prediction for a given store and date."""
    model = _load_model()
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Check S3 configuration.")

    try:
        horizon = pd.DataFrame(
            {
                "Store": [req.store_id],
                "Date": [pd.Timestamp(req.date)],
                "Promo": [int(req.promo)],
            }
        )
        prediction = model.predict(horizon)
        predicted_value = float(prediction.iloc[0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")

    return PredictionResponse(
        store_id=req.store_id,
        date=req.date,
        predicted_sales=round(predicted_value, 2),
    )


@app.get("/segments", response_model=list[SegmentResponse])
def segments() -> list[SegmentResponse]:
    """Return segment assignments for all stores."""
    try:
        from src.models.segmentation import build_store_profiles, segment_stores

        df = _generate_sample_data()
        profiles = build_store_profiles(df)
        segmented = segment_stores(profiles, n_clusters=4)
        return [
            SegmentResponse(store_id=int(row["Store"]), segment=int(row["Segment"]))
            for _, row in segmented.iterrows()
        ]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Segmentation failed: {e}")
