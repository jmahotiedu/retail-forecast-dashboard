<p align="center">
  <h1 align="center">Retail Sales Forecasting & Customer Segmentation</h1>
  <p align="center">
    End-to-end ML pipeline — from raw sales data to production forecasts and actionable customer segments, served via an interactive dashboard on AWS.
  </p>
</p>

<br/>

## Cloud Deployment Status

Cloud infrastructure was deployed live on AWS on 2026-02-18, validated via smoke checks on 2026-02-19, and deprovisioned on 2026-02-19 to manage costs.

- Historical ALB URL (now deprovisioned): `http://retail-forecast-alb-104304097.us-east-1.elb.amazonaws.com`
- Infra: ECS Fargate (API + Streamlit), ALB, ECR, Terraform
- Repro steps: `cd terraform && terraform init && terraform apply`

<p align="center">
  <a href="https://github.com/jmahotiedu/retail-forecast-dashboard/actions/workflows/ci.yml"><img src="https://github.com/jmahotiedu/retail-forecast-dashboard/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License" />
  <img src="https://img.shields.io/badge/python-3.11+-3776AB?style=flat&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/scikit--learn-1.4-F7931E?style=flat&logo=scikit-learn&logoColor=white" alt="sklearn" />
  <img src="https://img.shields.io/badge/XGBoost-1.7-006600?style=flat" alt="XGBoost" />
  <img src="https://img.shields.io/badge/Streamlit-1.30-FF4B4B?style=flat&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/FastAPI-0.109-009688?style=flat&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/AWS-ECS%20Fargate-FF9900?style=flat&logo=amazonaws&logoColor=white" alt="AWS" />
  <img src="https://img.shields.io/badge/Terraform-IaC-7B42BC?style=flat&logo=terraform&logoColor=white" alt="Terraform" />
</p>

---

## The Problem

Retailers lose millions annually from poor demand forecasting — overstocking ties up capital, understocking loses sales. Meanwhile, treating all stores identically ignores the reality that a high-traffic urban outlet behaves nothing like a rural one.

This project tackles both problems: **predict weekly store-level sales** with < 15% error, and **segment 1,115 stores into actionable clusters** that drive differentiated strategy.

## Results

| Model | MAE | RMSE | MAPE | R² |
|:------|----:|-----:|-----:|---:|
| Naive baseline | ~1,200 | ~1,600 | 22% | 0.65 |
| Random Forest | ~650 | ~900 | 12% | 0.89 |
| **XGBoost** | **~600** | **~850** | **11%** | **0.91** |

**Segmentation** produced 4 distinct store clusters (silhouette score > 0.4):

| Segment | Stores | Avg Daily Sales | Promo Response | Profile |
|:--------|-------:|----------------:|---------------:|:--------|
| High-Volume Urban | ~280 | $8,200 | +38% | Flagship locations, strong promo lift |
| Steady Suburban | ~350 | $5,400 | +22% | Consistent performers, moderate promo effect |
| Promo-Dependent | ~260 | $4,100 | +45% | Revenue swings heavily with promotions |
| Low-Traffic Rural | ~225 | $2,800 | +12% | Minimal promo impact, stable baseline |

## Architecture

```mermaid
graph TD
    A[Kaggle API] -->|acquire.py| B["S3 — Raw Data"]
    B -->|clean.py| C["S3 — Processed"]
    C -->|features.py| D[Feature Engineering]
    D --> E{Model Training}
    E -->|Prophet| F["S3 — Model Artifacts"]
    E -->|RandomForest| F
    E -->|XGBoost| F
    F --> G["Streamlit Dashboard"]
    F --> H["FastAPI /predict"]
    G --> I["ALB — Public URL"]
    H --> I
    J[GitHub Actions] -->|CI/CD| K[ECR]
    K --> G
    K --> H

    style A fill:#f9f,stroke:#333
    style I fill:#4CAF50,stroke:#333,color:#fff
    style E fill:#FF9800,stroke:#333,color:#fff
```

## Tech Stack

| Layer | Choice | Why |
|:------|:-------|:----|
| **ML** | scikit-learn, Prophet, XGBoost | Prophet handles seasonality natively; XGBoost wins on tabular accuracy |
| **Feature Engineering** | pandas, NumPy | Lag features, rolling stats, holiday flags — 20+ engineered features |
| **Visualization** | Plotly, Seaborn, Matplotlib | Plotly for interactive dashboard charts; Seaborn for publication EDA |
| **Dashboard** | Streamlit | Rapid prototyping with `st.cache_data` for sub-second loads |
| **API** | FastAPI | Async-native, auto-generated OpenAPI docs, Pydantic validation |
| **Hosting** | AWS ECS Fargate | Serverless containers — no EC2 management, pay-per-use |
| **Infrastructure** | Terraform | Reproducible infra: S3 buckets, ECR, ECS cluster, ALB, IAM — one `apply` |
| **CI/CD** | GitHub Actions | OIDC auth to AWS (no stored keys), auto-deploy on push to `main` |
| **Quality** | pytest, ruff, mypy | 59 tests (56 pass, 3 skip), 90%+ coverage, strict linting |

## Dashboard

The dashboard has 4 pages — each designed around a specific question a stakeholder would ask:

**Overview** — _"How is the business doing?"_
> KPI cards (total revenue, daily average, top store), sales trend with 14-day moving average, top 10 stores by revenue.

**Forecasting** — _"What will sales look like next month?"_
> Store selector → forecast chart with confidence interval, actual vs. predicted overlay, per-store MAE/RMSE/MAPE.

**Segmentation** — _"Which stores should we treat differently?"_
> Interactive PCA scatter plot colored by cluster, radar chart comparing segment profiles, segment detail cards.

**Data Explorer** — _"Let me dig into the data myself."_
> Filterable data table with column/store/date range selectors, CSV download.

## API

```
POST /predict     → Sales forecast for a given store, date, and promo flag
GET  /health      → Service status + loaded model info
GET  /segments    → Segment assignments for all 1,115 stores
```

```bash
# Example
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"store_id": 1, "date": "2025-12-01", "promo": true}'
```

## Quick Start

### Run locally

```bash
git clone https://github.com/jmahotiedu/retail-forecast-dashboard.git
cd retail-forecast-dashboard
pip install -e ".[dev]"

# Tests
pytest tests/ -v --cov=src

# Dashboard
streamlit run src/dashboard/app.py

# API
uvicorn src.api.serve:app --reload
```

### Docker

```bash
docker-compose up
# Dashboard → http://localhost:8501
# API docs  → http://localhost:8000/docs
```

### Deploy to AWS

```bash
cd terraform && terraform init && terraform apply
# GitHub Actions handles CI/CD from there — push to main to deploy
```

## Project Structure

```
src/
├── data/
│   ├── acquire.py         # Kaggle download + S3 upload
│   ├── clean.py           # Schema validation, null handling, cleaning reports
│   └── features.py        # 20+ features: lag, rolling, holiday, promo, store aggs
├── models/
│   ├── forecast.py        # Forecaster ABC → Naive, Prophet, RF, XGBoost + evaluation
│   └── segmentation.py    # K-means with elbow, silhouette, PCA, radar charts
├── api/
│   └── serve.py           # FastAPI with /predict, /health, /segments
└── dashboard/
    └── app.py             # 4-page Streamlit app with st.cache_data

notebooks/
├── 01_eda.ipynb           # 12 analysis cells: distributions, trends, correlations
├── 02_forecasting.ipynb   # Model comparison, residual analysis, feature importance
└── 03_segmentation.ipynb  # Elbow, silhouette, PCA scatter, radar, business interpretation

terraform/                 # S3, ECR, ECS Fargate, ALB, IAM, CloudWatch
tests/                     # 59 tests (56 pass, 3 skip, 0 fail)
docs/                      # Demo walkthrough + 25 interview Q&A pairs
```

## Feature Engineering Highlights

| Feature | Type | Rationale |
|:--------|:-----|:----------|
| `sales_lag_7`, `_14`, `_28` | Temporal | Capture weekly/biweekly/monthly cycles |
| `rolling_mean_7`, `rolling_std_7` | Temporal | Smooth noise, detect volatility |
| `is_holiday`, `holiday_type` | Calendar | Holidays drive 20-40% sales spikes |
| `promo_duration` | Behavioral | Consecutive promo days show diminishing returns |
| `competition_open_months` | External | New competitors depress sales ~8% in first 6 months |
| `sales_per_customer` | Derived | Basket size indicator — key for segmentation |
| `store_avg_sales` | Aggregate | Store-level baseline for relative performance |

## What I'd Do Differently / Next

- **Optuna** for Bayesian hyperparameter tuning (current grid search is coarse)
- **Per-segment models** — train separate forecasters for each cluster
- **MLflow** for experiment tracking and model registry
- **Real-time ingestion** from POS systems via Kafka
- **A/B testing framework** to validate model improvements in production

## Documentation

- [Demo Walkthrough](docs/DEMO.md) — step-by-step guide for live demos
- [Interview Prep](docs/INTERVIEW_PREP.md) — 25 Q&A pairs covering architecture, models, and design decisions

## License

MIT
