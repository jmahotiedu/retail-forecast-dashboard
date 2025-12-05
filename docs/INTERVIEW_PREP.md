# Interview Preparation Guide

20+ anticipated questions and answers covering the Retail Sales Forecasting & Customer Segmentation Dashboard.

---

## Dataset & Problem

### 1. Why did you choose the Rossmann Store Sales dataset?

It is a well-known, real-world retail dataset from a Kaggle competition with 1,115 stores and over 1 million rows. It has realistic challenges: missing values, multiple store types, promotions, holidays, and competition effects. It demonstrates practical data science skills that translate directly to retail analytics roles.

### 2. What business problem are you solving?

Two core problems: (a) forecasting daily store-level sales to optimize inventory planning and staffing, and (b) segmenting stores into actionable clusters to enable targeted marketing and operational strategies.

### 3. How did you handle missing data?

CompetitionDistance had ~25% missing values, filled with the median (robust to outliers). CompetitionOpenSince fields were used when available and gracefully handled as NaN when missing. Closed-store rows (Open=0) were filtered out since they contribute no meaningful sales signal.

---

## Data Cleaning & Feature Engineering

### 4. What data cleaning steps did you apply?

Date parsing to datetime, sorting by Store+Date for temporal ordering, median imputation for CompetitionDistance, removal of closed-store rows, and validation that no negative sales exist. A cleaning report tracks rows before/after, nulls removed, and column-level statistics.

### 5. What features did you engineer?

- **Temporal**: DayOfWeek, Month, Year, WeekOfYear
- **Lag features**: Sales 7, 14, and 28 days ago (per store, respecting time ordering)
- **Rolling statistics**: 7-day rolling mean and std (shifted by 1 to prevent leakage)
- **Store aggregates**: Average sales, sales rank across stores
- **Domain**: PromoDuration (consecutive promo days), SalesPerCustomer, CompetitionOpenMonths, IsHoliday

### 6. How do you prevent data leakage in feature engineering?

All lag and rolling features use `shift()` to ensure only past data is used. The rolling window uses `shift(1).rolling()` so the current day's sales is never included. Train/test split is strictly time-based (last 6 weeks held out), never random.

---

## Model Selection

### 7. Why did you choose these specific models?

- **Naive (last-week-same-day)**: Essential baseline to prove models add value
- **Prophet**: Strong for single-store time series with interpretable seasonality decomposition and built-in holiday handling
- **Random Forest**: Robust tree ensemble that handles non-linear relationships and feature interactions without much tuning
- **XGBoost**: State-of-the-art gradient boosting that typically wins tabular data competitions; good for benchmarking against RF

### 8. How do you evaluate model performance?

Four metrics: MAE (interpretable, in dollars), RMSE (penalizes large errors), MAPE (percentage-based, comparable across stores), and R-squared (variance explained). MAPE is the primary metric for business reporting since it is scale-invariant.

### 9. What was your best model's performance?

On the 6-week holdout, tree-based models (RF/XGBoost) achieved MAPE < 15% and R-squared > 0.85, significantly outperforming the naive baseline (typically 20-30% MAPE reduction).

### 10. Why not use LSTM or other deep learning models?

For tabular time-series with <1M rows, gradient boosting consistently outperforms deep learning in both accuracy and training time. LSTMs add complexity without clear benefit here. If we had millions of rows across thousands of stores with complex sequential dependencies, deep learning would be worth exploring.

---

## Customer Segmentation

### 11. Why K-means for segmentation?

K-means is interpretable, fast, and well-suited for the moderate dimensionality (5 features, ~1000 stores). The clusters are centroid-based, making segment profiles easy to explain to business stakeholders. We validated with silhouette analysis.

### 12. How did you determine the number of clusters?

Combined the elbow method (inertia vs k) with silhouette analysis (cluster separation quality). The silhouette score identifies the k that maximizes inter-cluster distance relative to intra-cluster distance.

### 13. How do you validate that segments are meaningful?

Three checks: (a) silhouette score > 0.4 confirms statistical separation, (b) no degenerate clusters (< 5% of stores), and (c) business interpretability -- each segment maps to a distinct operational profile.

---

## AWS Architecture

### 14. Why AWS ECS Fargate over EC2?

Fargate is serverless: no instance management, automatic scaling, and pay-per-second billing. For a demo dashboard with intermittent traffic, Fargate avoids idle EC2 costs. It also simplifies deployment since we just push a Docker image.

### 15. Why S3 for data storage?

S3 is the standard data lake foundation: durable (11 nines), cheap, integrates with every AWS service, and supports Parquet for columnar analytics. The three-bucket pattern (raw/processed/models) follows data lake best practices.

### 16. How is the infrastructure managed?

All AWS resources are Terraform-managed: S3 buckets, ECR repository, ECS cluster, ALB, and security groups. `terraform plan` shows changes before applying, and `terraform destroy` tears everything down cleanly to minimize costs.

### 17. How does CI/CD work?

GitHub Actions CI runs on every push: installs dependencies, runs ruff lint, runs pytest with coverage. The deploy workflow builds a Docker image, pushes to ECR, and updates the ECS service. All automated, no manual steps.

---

## Scaling & Production

### 18. How would you scale this to 10,000 stores?

- **Data**: Move to Spark or Dask for parallel feature engineering
- **Training**: Per-store or per-cluster models trained in parallel (Spark/Ray)
- **Serving**: Auto-scaling ECS tasks behind ALB; model caching in Redis
- **Storage**: Partitioned Parquet in S3, or Redshift for SQL analytics

### 19. How would you handle real-time predictions?

Replace batch prediction with a FastAPI endpoint (already built). Model loaded once at startup, cached in memory. For sub-100ms latency, use a lightweight model (XGBoost) with pre-computed features. For real-time feature computation, add a feature store (Feast/DynamoDB).

### 20. How would you retrain models automatically?

Add an Airflow DAG that runs weekly: pull new data from S3, retrain all models, evaluate against a holdout set, and only promote to production if metrics improve. Model versioning via MLflow or S3 key prefixes.

---

## Reproducibility

### 21. How do you ensure reproducibility?

- Fixed random seeds (42) for all stochastic operations
- Pinned dependency versions in pyproject.toml
- Docker for environment consistency
- Terraform for infrastructure reproducibility
- Time-based splits (not random) for deterministic evaluation

### 22. How do you track experiments?

Currently: model parameters saved via `get_params()`, metrics logged in notebooks and comparison DataFrames. In production: would integrate MLflow for experiment tracking, model registry, and artifact storage.

---

## Challenges & Lessons

### 23. What was the biggest challenge?

Feature engineering without data leakage. It is easy to accidentally include future information in lag/rolling features. The solution was rigorous use of `shift()` and time-based (never random) train/test splits, with explicit tests verifying that first N rows per store have NaN for lag-N features.

### 24. What would you do differently?

- Add hyperparameter tuning (Optuna or sklearn GridSearch)
- Implement per-cluster models instead of a single global model
- Add a proper feature store for production serving
- Include confidence calibration for prediction intervals

### 25. What did you learn?

The importance of starting with a strong baseline (naive model) before adding complexity. Also, that clean data pipelines with validation (schema checks, cleaning reports) are just as important as model accuracy for production readiness.
