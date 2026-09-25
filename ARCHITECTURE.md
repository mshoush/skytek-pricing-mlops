# Architecture

How the Skytek Pricing MLOps stack fits together, and why each piece is there.

---

## What the system does

Given a **used aircraft part** described by a handful of attributes
(generation, storage size, grade, customer channel, sale month), predict a
**fair market price** with a **conformal confidence interval**, and monitor
the deployed model for drift over time.

Every prediction answers three questions:

1. **What is the price?** — point estimate
2. **How confident are we?** — lower and upper bounds
3. **Is this trustworthy right now?** — flagged for review if it diverges
   too far from recent comparable sales

The system also periodically **retrains** and **promotes** a new model when
drift is detected, without human intervention.

---

## Data flow at a glance

```
        ┌─────────────────┐
        │  Raw listings   │   data/raw/*.parquet
        └────────┬────────┘
                 │  pipelines/load.py
                 ▼
        ┌─────────────────┐
        │  Interim data   │   data/interim/listings.parquet
        └────────┬────────┘
                 │  pipelines/preprocess.py
                 ▼
        ┌─────────────────┐
        │  Features       │   data/processed/features.parquet
        └────────┬────────┘
                 │  pipelines/features.py
                 ▼
        ┌─────────────────────────────────────────┐
        │  Training pipeline                      │
        │  ─ per-segment model fitting            │
        │  ─ routing table generation             │
        │  ─ conformal calibration                │
        │  ─ MLflow logging + model registry      │
        └────────┬────────────────────────────────┘
                 │  pipelines/train.py, route.py, evaluate.py, promote.py
                 ▼
        ┌─────────────────┐
        │  MLflow         │   Registered models + aliases
        │  Model Registry │   "skytek_pricing@production" → vN
        └────────┬────────┘
                 │  loaded at API startup
                 ▼
        ┌─────────────────────────────────────────┐
        │  FastAPI serving                        │
        │  /predict, /model-info, /health         │
        └────────┬────────────────────────────────┘
                 │
        ┌────────┴──────────────┬─────────────────┐
        ▼                       ▼                 ▼
   Streamlit              Downstream         Inference
   dashboard              applications       monitoring
                                             (Airflow DAG)
```

---

## Components

### Data layer

**`data/raw/`** — untouched source listings (parquet or csv).

**`data/interim/`** — cleaned, typed, deduplicated. Schema-validated against
`configs/schema.yaml`. Still one row per listing.

**`data/processed/`** — engineered features + target. One row per
(listing, segment) with rolling aggregates, cyclical time features, and
encoded categoricals. This is what the training pipeline consumes.

**`data/windows/`** — paired `reference.parquet` and `current.parquet`
snapshots for drift detection. The reference window is the training-era
distribution; the current window is what's arriving now.

**Why separate stages?** Each stage is idempotent and testable. If feature
engineering has a bug, you re-run from `interim/` without re-downloading.
If the schema changes, you re-run from `raw/`.

---

### Model layer

**Per-segment models, not one global model.** The pricing task is
heterogeneous: a 128 GB Grade A B2B Gen 11 part behaves very differently
from a 512 GB Grade C B2C Gen 8 part. A single model either overfits the
large segments or underfits the small ones.

**Segment = (population × channel × family):**

| Axis | Values | Why |
|---|---|---|
| Population | `Gen8`, `Gen10`, `Gen11`, `Gen11_B`, `AllGen` | Hardware generation drives baseline price |
| Channel | `B2B`, `B2C`, `Combined` | Business vs. consumer pricing power differs |
| Family | `ridge`, `xgboost`, `lightgbm`, `catboost` | Different inductive biases for different segment sizes |

**Every (segment, family) combination is a candidate.** The training
pipeline fits each candidate, evaluates on a time-based holdout, and writes
the best family per segment into the routing table.

**Why this design?** It lets small segments fall back to `ridge` (which
generalizes with few samples) while large segments use gradient boosting
(which captures interactions ridge misses). `AllGen` acts as a fallback for
generations with too little data.

**Conformal intervals.** Point predictions are useful; confidence intervals
are *actionable*. A price of $500 with ±$20 bounds justifies an automatic
quote. The same price with ±$300 bounds demands human review.

The system uses **weighted split conformal prediction** (see
`src/conformal/weighted.py`): the training data is split into a proper
training set and a calibration set; residuals on the calibration set give
per-segment quantiles `q_hat`. At serving time, the prediction interval is
`[price - q_hat, price + q_hat]`.

The "weighted" part accounts for covariate shift — calibration points that
resemble the query more get more weight. `models/conformal_q.json` stores
the per-segment `q_hat` values, refreshed on every promotion.

---

### Registry and orchestration

**MLflow Tracking** records every training run: hyperparameters, metrics,
artifacts, and the fitted model itself. **Why:** reproducibility. Given a
run ID, anyone can reproduce the exact model that was served on a given
date.

**MLflow Model Registry** stores versioned models with aliases. The serving
stack queries `skytek_pricing@production` at startup, so promoting a new
model is atomic — no code change, no redeploy, just an alias update.

**Airflow** orchestrates three pipelines on schedules:

| DAG | Schedule | Purpose |
|---|---|---|
| `ingestion` | daily 06:00 UTC | `load` → `preprocess` → `features` |
| `training` | weekly, plus drift-triggered | `train` → `route` → `evaluate` → `promote` |
| `inference_monitoring` | every 6 hours | `prepare_windows` → `run_detection` → `branch` → `trigger_retrain` or `no_retrain` |

**Why Airflow?** The pipelines have real dependencies (training needs fresh
features; monitoring needs a fresh model), retry semantics (transient
failures shouldn't alert), and backfills (rerun a specific date). A cron
script gives you none of that.

The `inference_monitoring` DAG implements **closed-loop retraining**:
if drift severity is `critical`, its `branch` task triggers `training`
directly. The system heals itself.

---

### Serving layer

**FastAPI** exposes four endpoints:

| Endpoint | Purpose |
|---|---|
| `POST /predict` | one prediction + conformal interval |
| `GET /model-info` | routing table size, model count, q_hat coverage |
| `GET /health` | liveness + model version + alias |
| `GET /metrics` | Prometheus exposition of the above |
| `POST /forecast` | price sheet across generations/grades for one month |

**Why FastAPI?** Typed request/response models (Pydantic) validate inputs
at the boundary. OpenAPI docs are generated automatically at `/docs`. The
async runtime is fine for CPU-bound inference since scikit-learn releases
the GIL for `.predict()`.

**Model caching.** `Service.load()` runs once at process startup via an
`lru_cache` singleton (`get_service()`). Each container holds a warm copy
of all 45 segment models in RAM. First-request latency is under 10 ms.

**Recency guardrails.** `/predict` compares its output against recent
comparable sales. If the divergence exceeds
`configs/pipeline.yaml`'s `review.flag_if_divergence_from_recent_pct`
threshold, the response has `flagged_for_review: true` and the caller is
expected to route for human approval rather than auto-quote.

---

### Monitoring layer

**Prometheus** scrapes `/metrics` from the API every 15 seconds. It also
scrapes the **Pushgateway**, which is where Airflow DAGs push custom
metrics.

**Why Pushgateway?** Prometheus pulls metrics; it can't receive pushes.
Batch jobs (like the monitoring DAG) that finish in under a scrape interval
need to publish somewhere durable. Pushgateway is that somewhere.

**Grafana** reads Prometheus and renders dashboards. Alerts configured in
`infrastructure/docker/prometheus/alert_rules.yml` fire on:

- `ApiDown` — the API target unreachable for 2 minutes
- `HighPredictionLatency` — p95 latency over 1s for 5 minutes
- `DriftDetected` — model drift score over 0.3 for 10 minutes

**Drift detection itself** lives in `src/monitoring/drift.py` and runs on
two levels:

| Level | What it compares | Metric |
|---|---|---|
| Data drift | feature distributions, ref vs. current window | PSI per column |
| Prediction drift | predicted price distributions | KS statistic |
| Concept drift | model residuals | RMSE ratio |
| Quality drift | null rates, cardinality | per-category |
| Combined | weighted aggregation | severity ∈ {ok, warning, critical} |

When combined severity is `critical`, the DAG triggers retraining.

---

### Dashboard layer

**Streamlit** provides six operator-facing pages:

| Page | Answers |
|---|---|
| Overview | Is the stack up? What model is live? |
| Data Explorer | What's in the training data right now? |
| Features | Do feature distributions look sane? |
| Models | What's the routing table? Where are the artifacts? |
| Predict | Interactive point prediction + interval |
| Drift | PSI chart vs. the reference window |

The dashboard talks to the API over HTTP; it doesn't load models or data
directly except for the EDA pages, which read `data/` from a read-only bind
mount.

---

## Why this shape

The design commits to a few opinions:

1. **Small models, many of them.** 45 ridge/boosting models on segment
   subsets beat one global model. Each segment gets an architecture that
   suits its data volume.
2. **Uncertainty is mandatory.** Point predictions without intervals get
   ignored. Conformal intervals are the cheapest calibrated uncertainty you
   can attach to a non-probabilistic model.
3. **The registry is the source of truth.** Serving doesn't know about
   versions; it asks the registry for `production`. Promotion is the only
   way to change what's served.
4. **Monitoring closes the loop.** Drift fires retraining automatically.
   Nobody has to notice a dashboard turn red.
5. **One Makefile, one workflow.** Every operation is `make <target>`. See
   `workflow.md`.

---

## Where to read next

| For | See |
|---|---|
| How to run it | `README.md` |
| Day-to-day commands | `workflow.md` |
| Config file reference | `documentation.md` § Configs |
| Pipeline stage internals | `documentation.md` § Pipeline |
| Airflow DAG internals | `documentation.md` § DAGs |
| Troubleshooting | `documentation.md` § Troubleshooting |