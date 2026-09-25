# Skytek Pricing MLOps

End-to-end MLOps repo for two tasks:

1. **Forecast** the October 2026 selling price of Skytek Edge Gen 8 / 10 / 11 devices
   across grades, storage, and channel.
2. **Evaluate** Neptune's €370k offer for 1,000 Gen 11 128GB devices against
   model fair value, with a recommended counter and walk-away.

## What's inside

- Data-agnostic pipelines driven by YAML (`configs/schema.yaml`)
- Rolling 2-month-ahead backtest with MAE-based model routing
- Simplicity tolerance: simplest family within 5% of best MAE wins each segment
- Weighted split-conformal prediction intervals with recency half-life
- FastAPI serving from the routing table; Streamlit dashboard
- MLflow tracking + model registry
- Airflow DAGs: ingestion, training, monitoring → conditional retraining
- Prometheus + Grafana + Pushgateway drift alerting
- End-to-end offline verification (`make verify-offline`)

## Quickstart

```bash
git clone <this-repo>
cd skytek-pricing-mlops
make env-setup
make up                 # 8 services
# Airflow     http://localhost:8080  (admin/admin)
# MLflow      http://localhost:5000
# FastAPI     http://localhost:8000/docs
# Streamlit   http://localhost:8501
# Grafana     http://localhost:3000  (admin/admin)