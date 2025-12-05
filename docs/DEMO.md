# Demo Walkthrough

Step-by-step guide for demonstrating the Retail Sales Forecasting & Customer Segmentation Dashboard.

## Prerequisites

- Python 3.11+
- Docker and Docker Compose
- AWS CLI configured (for cloud deployment)
- Kaggle API key (for real data; sample data works without it)

## Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/your-username/retail-forecast-dashboard.git
cd retail-forecast-dashboard

# 2. Create virtual environment and install
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e ".[dev]"

# 3. Run tests to verify setup
pytest tests/ -v

# 4. Lint check
ruff check src/ tests/
```

## Running Each Component

### EDA Notebook

```bash
jupyter notebook notebooks/01_eda.ipynb
```

Walk through each cell to show:
- Dataset overview (shape, types, missing values)
- Sales distribution analysis
- Time series trends with moving averages
- Promotion impact (20% sales lift)
- Store-level variation
- Holiday effects

### Forecasting Notebook

```bash
jupyter notebook notebooks/02_forecasting.ipynb
```

Demonstrates:
- Feature engineering pipeline
- Time-based train/test split (last 6 weeks)
- Model comparison: Naive vs Random Forest vs XGBoost
- Actual vs predicted plots with confidence intervals
- Residual analysis and feature importance

### Segmentation Notebook

```bash
jupyter notebook notebooks/03_segmentation.ipynb
```

Shows:
- Store profile construction
- Elbow method and silhouette analysis for optimal k
- PCA scatter plot colored by segment
- Radar chart comparing segment profiles
- Business interpretation of segments

### Streamlit Dashboard

```bash
streamlit run src/dashboard/app.py
```

Four pages to demonstrate:
1. **Overview**: KPI cards, sales trend with 14-day MA, top stores bar chart
2. **Forecasting**: Store selector, forecast chart with CI, MAE/RMSE/MAPE metrics
3. **Segmentation**: Interactive PCA scatter, radar chart, segment filter
4. **Data Explorer**: Column/store/date filters, CSV download

### FastAPI Endpoint

```bash
uvicorn src.api.serve:app --reload
```

Open http://localhost:8000/docs for interactive API docs:
- `GET /health` -- service status and model info
- `POST /predict` -- sales prediction for store/date
- `GET /segments` -- segment assignments for all stores

### Docker

```bash
docker-compose up
# Dashboard: http://localhost:8501
# API: http://localhost:8000/docs
```

## Key Things to Show in a Demo

1. **End-to-end pipeline**: Raw data -> cleaning -> features -> models -> dashboard
2. **Interactive visualizations**: Hover over charts for details, filter by store/segment
3. **Model comparison**: Show the metrics table and explain why tree models beat naive
4. **Business insights**: Segment descriptions and actionable recommendations
5. **Production readiness**: Docker, Terraform, CI/CD, API endpoint

## Talking Points for Each Screen

### Overview Page
- "This dashboard aggregates sales data across all stores. The KPI cards give an at-a-glance view of total revenue, average daily sales, and the top-performing store."
- "The trend line with 14-day moving average smooths out daily noise and reveals seasonal patterns."

### Forecasting Page
- "We can drill into any individual store. The forecast uses engineered features including lag values, rolling statistics, and promotion flags."
- "The confidence interval widens during volatile periods, giving us a realistic uncertainty estimate."

### Segmentation Page
- "K-means clustering groups stores into actionable segments. The PCA projection shows clear separation between clusters."
- "The radar chart reveals each segment's profile -- some are high-volume with low promo response, others are promo-driven."

### Data Explorer Page
- "For ad-hoc analysis, the data explorer provides filtered access to the underlying data with CSV export."

## AWS Deployment

```bash
cd terraform
terraform init
terraform plan
terraform apply

# Build and push Docker image
aws ecr get-login-password | docker login --username AWS --password-stdin <account>.dkr.ecr.us-east-1.amazonaws.com
docker build -t retail-forecast .
docker tag retail-forecast:latest <account>.dkr.ecr.us-east-1.amazonaws.com/retail-forecast:latest
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/retail-forecast:latest
```

The dashboard will be accessible via the ALB public URL output by Terraform.
