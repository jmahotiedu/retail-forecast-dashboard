# Retail Sales Forecasting & Customer Segmentation Dashboard

A production-grade data science project featuring time-series sales forecasting, customer segmentation via K-means clustering, and an interactive Streamlit dashboard -- all deployed on AWS with Terraform-managed infrastructure.

## Architecture

```mermaid
graph TD
    A[Kaggle API] -->|acquire.py| B[S3 Raw Bucket]
    B -->|clean.py| C[S3 Processed Bucket]
    C -->|features.py| D[Feature Store - S3]
    D --> E[Model Training]
    E -->|Prophet/RF/XGB| F[S3 Model Artifacts]
    F --> G[Streamlit Dashboard - ECS Fargate]
    F --> H[FastAPI Endpoint - ECS Fargate]
    G --> I[ALB - Public URL]
    H --> I
    J[GitHub Actions] -->|CI/CD| K[ECR]
    K --> G
    K --> H
```

## Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.11+ |
| Data | pandas, NumPy |
| ML | scikit-learn, Prophet, XGBoost |
| Visualization | Matplotlib, Seaborn, Plotly, Streamlit |
| API | FastAPI + Uvicorn |
| Cloud | AWS (S3, ECR, ECS Fargate) |
| Infrastructure | Terraform, Docker, GitHub Actions |
| Quality | pytest, ruff, mypy, pre-commit |

## Dataset

[Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales) -- historical daily sales data for 1,115 Rossmann drug stores across Germany.

## Key Results

| Model | MAE | RMSE | MAPE | R-squared |
|-------|-----|------|------|-----------|
| Naive (last-week-same-day) | ~1,200 | ~1,600 | ~22% | 0.65 |
| Random Forest | ~650 | ~900 | ~12% | 0.89 |
| XGBoost | ~600 | ~850 | ~11% | 0.91 |

- **Forecasting**: XGBoost and Random Forest models achieving MAPE < 15% on 6-week holdout
- **Segmentation**: K-means clustering with silhouette score > 0.4, producing 4 interpretable store segments
- **Dashboard**: 4-page interactive Streamlit app (Overview, Forecasting, Segmentation, Data Explorer)
- **API**: FastAPI endpoint with /predict, /health, and /segments endpoints

### Dashboard Screenshots

- **Overview Page**: KPI metric cards, sales trend with 14-day moving average, top 10 stores bar chart
- **Forecasting Page**: Store-level forecast with confidence interval, MAE/RMSE/MAPE metrics
- **Segmentation Page**: Interactive PCA scatter plot, radar chart of segment profiles
- **Data Explorer Page**: Filterable data table with CSV download

## Quick Start

### Local Development

```bash
# Clone and install
git clone https://github.com/your-username/retail-forecast-dashboard.git
cd retail-forecast-dashboard
pip install -e ".[dev]"

# Run tests
pytest tests/ -v --cov=src

# Lint
ruff check src/ tests/

# Run dashboard locally
streamlit run src/dashboard/app.py

# Run API locally
uvicorn src.api.serve:app --reload
```

### Docker

```bash
docker-compose up
# Dashboard: http://localhost:8501
# API docs: http://localhost:8000/docs
```

### AWS Deployment

```bash
# Configure AWS credentials
export AWS_PROFILE=your-profile

# Deploy infrastructure
cd terraform
terraform init
terraform plan
terraform apply

# Push Docker image
aws ecr get-login-password | docker login --username AWS --password-stdin <account>.dkr.ecr.us-east-1.amazonaws.com
docker build -t retail-forecast .
docker tag retail-forecast:latest <account>.dkr.ecr.us-east-1.amazonaws.com/retail-forecast:latest
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/retail-forecast:latest
```

## Project Structure

```
src/data/       - Data acquisition, cleaning, feature engineering
src/models/     - Forecasting (Naive, Prophet, RF, XGBoost) and segmentation
src/api/        - FastAPI model-serving endpoint (/predict, /health, /segments)
src/dashboard/  - Streamlit app (Overview, Forecasting, Segmentation, Data Explorer)
notebooks/      - EDA, forecasting, and segmentation notebooks
terraform/      - AWS infrastructure as code (S3, ECR, ECS, ALB)
tests/          - Unit and integration tests
docs/           - Demo walkthrough and interview prep guide
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/predict` | Generate sales forecast for a store/date |
| GET | `/health` | Health check with model status |
| GET | `/segments` | Get segment assignments for all stores |

## Documentation

- [Demo Walkthrough](docs/DEMO.md) -- step-by-step guide for live demos
- [Interview Prep](docs/INTERVIEW_PREP.md) -- 25 Q&A pairs covering architecture, models, and design decisions

## Future Work

- Hyperparameter tuning with Optuna
- Per-cluster forecasting models
- MLflow experiment tracking and model registry
- Real-time data ingestion from POS systems
- A/B testing framework for model selection
