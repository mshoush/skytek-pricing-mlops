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

The system also **evaluates bulk offers** against a policy engine, and
**retrains and promotes new models** without human intervention when drift
is detected.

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
        │  Features       │   data/processed/features.parquet  (16 cols)
        └────────┬────────┘
                 │  pipelines/features.py
                 ▼
        ┌─────────────────────────────────────────┐
        │  Tuning (optional, closure engine only) │
        │  Optuna + Hyperband per (pop × channel) │
        │  Logs to MLflow / skytek_pricing_tuning │
        │  Writes data/processed/v2/tuned_params  │
        └────────┬────────────────────────────────┘
                 │  pipelines/tune_v2.py  (via Airflow tuning DAG)
                 ▼
        ┌─────────────────────────────────────────┐
        │  Training pipeline                      │
        │  ─ per-segment model fitting (closure)  │
        │  ─ rolling backtest per family          │
        │  ─ routing table generation             │
        │  ─ conformal calibration                │
        │  ─ MLflow logging + model registry      │
        └────────┬────────────────────────────────┘
                 │  pipelines/train_v2.py, route.py, evaluate.py, promote.py
                 ▼
        ┌─────────────────┐
        │  MLflow         │   Registered models + aliases
        │  Model Registry │   skytek_pricing@production → vN
        └────────┬────────┘
                 │  loaded at API startup
                 ▼
        ┌─────────────────────────────────────────┐
        │  FastAPI serving                        │
        │  /predict, /predict/batch, /forecast,   │
        │  /model-info, /health, /metrics,        │
        │  /tuning-status, /tuning-leaderboard    │
        └────────┬────────────────────────────────┘
                 │
        ┌────────┴──────────┬─────────────────┬────────────────┐
        ▼                   ▼                 ▼                ▼
   Streamlit           Bulk-offer        Downstream       Inference
   dashboard (10p)     policy engine     apps             monitoring
                                                            (Airflow DAG)
```

---

## Two engines

The pipeline supports two interchangeable modes, selected by
`configs/pipeline.yaml → training.engine`. Every reader and writer of
evidence, models, or routing resolves paths through `src/paths.py`, so
switching engines is a one-key config change.

| | `legacy` | `closure` |
|---|---|---|
| Evidence | `data/processed/` | `data/processed/v2/` |
| Model bundles | `models/store/` | `models/store_v2/` |
| Backtest | 4-fold expanding | rolling monthly origins |
| Families | ridge, linear, catboost | 6 (see below) |
| Tuning | none | Optuna + Hyperband |
| Encoding | one-hot | OOF smoothed target |
| Models | 45 | 90 |

**Closure families (6):**

| Family | What it does |
|---|---|
| `naive_decay` | Segment median + segment log-slope × horizon. No fit. |
| `recent_median` | Segment 3-month median. No fit. |
| `rolling_ridge` | Ridge on OOF-target-encoded categoricals. |
| `rolling_catboost` | CatBoost with fixed hyperparameters. |
| `rolling_catboost_tuned` | CatBoost with Optuna-tuned per-segment params. |
| `rolling_catboost_mono` | CatBoost tuned + monotone age constraint. |

**Legacy families (3):** ridge, linear, catboost.

---

## Components

### Data layer

**`data/raw/`** — untouched source listings.

**`data/interim/`** — cleaned, typed, deduplicated.

**`data/processed/`** — engineered features + target. This is what both
engines consume.

**`data/windows/`** — paired `reference.parquet` and `current.parquet`
snapshots for drift detection.

**Why separate stages?** Each is idempotent and testable. Rerun from
`interim/` if feature engineering has a bug, from `raw/` if the schema
changed.

---

### Feature layer

`src/features/build.py` produces **16 columns**:

| Group | Columns |
|---|---|
| Static | `storage_gb`, `months_on_market`, `age_at_sale_days` |
| Calendar | `month_sin`, `month_cos`, `quarter` |
| Rolling 30-day | `recent_price_30d`, `recent_volume_30d` |
| Segment dynamics | `seg_roll_3m_median`, `seg_slope_6m` |
| Categorical | `generation`, `grade`, `customer_type` |
| Passthrough | `sale_date`, `release_date`, `total_price` (target) |

Every rolling feature uses `shift(1)` inside the segment group, so no row
ever sees its own target.

---

### Model layer

**Not one model — a routing-table ensemble.** The pricing task is
heterogeneous: a 128 GB Grade A B2B Gen 11 part behaves very differently
from a 512 GB Grade C B2C Gen 8 part.

**Segment = (population × channel):**

| Axis | Values |
|---|---|
| Population | `Gen8`, `Gen10`, `Gen11`, `Gen11_B` (Gen 11 Grade B only), `AllGen` |
| Channel | `B2B`, `B2C`, `Combined` |

**Family eligibility** (closure engine):

| Family | Fits when |
|---|---|
| `naive_decay`, `recent_median` | always (no fitted params) |
| `rolling_ridge` | always |
| `rolling_catboost` | always |
| `rolling_catboost_tuned` | per (pop, chan) tuned params exist |
| `rolling_catboost_mono` | same as tuned, plus monotone age constraint |

**Rolling backtest** (`src/models/backtest.py`): for each monthly origin T,
train on `sale_date ≤ T`, score on `[T + horizon, T + horizon + 1)`. Metrics
in EUR space: MAE, RMSE, MAPE, bias, plus **overfit gap** (val MAE vs
train MAE).

**Routing** (`src/routing/selector.py`): the router picks the family with
lowest backtest MAE per cell — never a rule, always from evidence.

**Smearing correction** (Duan's): models train on `log(total_price)`, are
inverted with `exp(pred) × smearing`, where `smearing = mean(exp(residuals))`.

---

### Tuning layer

`src/models/tuning.py` wraps Optuna with Hyperband pruning:

```
for trial in 20 trials:
    for origin in ~22 monthly origins:
        fit family at origin, score, report running MAE
        if Hyperband says prune, kill the trial
    keep trial if it reached the end
```

Search spaces:

| Family | Hyperparameters |
|---|---|
| `ridge` | `alpha` ∈ [1e-3, 100] log |
| `catboost` | `iterations` ∈ [100, 600] step 50 · `learning_rate` ∈ [0.01, 0.2] log · `depth` ∈ [3, 8] · `l2_leaf_reg` ∈ [1, 10] log |

`pipelines/tune_v2.py` runs 15 combos × 2 families = **30 studies**, writes
`data/processed/v2/tuned_params.json` **incrementally** (crash-safe), and
logs every trial to MLflow as a nested run.

---

### Registry and orchestration

**MLflow Tracking** records every training and tuning run.
**MLflow Model Registry** stores versioned models with aliases.

**Airflow** orchestrates four DAGs:

| DAG | Schedule | Purpose |
|---|---|---|
| `ingestion` | daily 06:00 | load → preprocess → features |
| `tuning` | weekly Sun 03:00 | 30 Optuna studies, checkpoint to `tuned_params.json` |
| `training` | weekly Mon 04:00 + drift-triggered | train → route → evaluate → promote |
| `inference_monitoring` | every 6 hours | prepare_windows → run_detection → branch → trigger_retrain or no_retrain |

**Closed-loop retraining**: `inference_monitoring` fires `training` via a
`TriggerDagRunOperator` when combined drift severity is `critical`. No
human in the loop.

The training DAG's `promote` task writes `data/promotion_state.json` with
a monotonically increasing `version` counter. The API's `/health` reads
it.

---

### Serving layer

**FastAPI** exposes eight endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness + model version + counts |
| `POST /predict` | one prediction + conformal interval |
| `POST /predict/batch` | batch variant of `/predict` |
| `GET /model-info` | model count, routing size, q_hat coverage |
| `GET /metrics` | Prometheus exposition (custom gauges) |
| `POST /forecast` | price sheet across the (gen, grade, storage, channel) grid |
| `GET /tuning-status` | checkpoint progress of the tuning sweep |
| `GET /tuning-leaderboard` | MLflow-sourced leaderboard of studies |

**Model caching.** `Service.load()` runs once at startup via an `lru_cache`
singleton. Each container holds every bundle in RAM. Warm prediction
latency is ~4 ms.

**Recency guardrails.** `/predict` compares its output against recent
comparable sales. If the divergence exceeds the pipeline's review
threshold, the response has `flagged_for_review: true` and the caller is
expected to route for human approval.

---

### Offer policy engine

`src/offer/recommender.py` — a pure function that takes an offer amount,
per-grade reference prices, a cost basis, and conformal interval bounds,
and returns a verdict (ACCEPT / COUNTER / CONDITIONAL / REJECT) with a
counter range, a floor, and a rationale.

The engine blends:

- **model point estimates** for cells the model didn't flag
- **recent actual median** for cells the model flagged for review
- **cost basis × 1.10** as a bottom-line floor

Thresholds are multipliers of the review-adjusted fair value, so the same
engine produces different numbers whenever the model is retrained.

---

### Monitoring layer

**Prometheus** scrapes `/metrics` from the API every 15 seconds and pushes
from **Pushgateway** (used by Airflow DAGs).

**Grafana** renders dashboards. Alerts (`alert_rules.yml`):

| Alert | Condition |
|---|---|
| `ApiDown` | `up{job="api"} == 0` for 2m |
| `HighPredictionLatency` | p95 > 1s for 5m |
| `DriftDetected` | drift score > 0.3 for 10m |

**Four drift detectors** in `src/monitoring/drift.py`:

| Signal | What it compares | Metric |
|---|---|---|
| Data | feature distributions | PSI per column |
| Prediction | predicted price distributions | KS statistic |
| Concept | model residuals | RMSE ratio |
| Quality | null rates, cardinality | per-category novelty |

Combined severity is a weighted vote; **any** `critical` → combined is
`critical`. The monitoring DAG then fires retraining.

---

### Dashboard layer

**Streamlit** provides ten pages:

| Page | Answers |
|---|---|
| Slide Deck | Six-step data science lifecycle, mapped to the project |
| Overview | Is the stack up? What model is live? |
| Data Explorer | What's in the training data right now? |
| Features | Do feature distributions look sane? |
| Models | Routing table + artifact inventory |
| Predict | Interactive point prediction + interval |
| Forecast (T1) | October price sheet vs. recent actuals |
| Offer (T2) | Bulk-offer evaluation with the policy engine |
| Drift | PSI chart vs. the reference window |
| Tuning | Interactive leaderboard, heatmap, hyperparameter scatter |

The dashboard reads `data/`, `models/`, and `configs/` from read-only bind
mounts, and calls the API over HTTP for live predictions.

---

## Why this shape

1. **Small models, many of them.** 90 segment models beat one global model.
2. **Uncertainty is mandatory.** Conformal intervals are the cheapest
   calibrated uncertainty you can attach to a non-probabilistic model.
3. **Tuning is a first-class step.** 30 studies logged to MLflow, output
   consumed by training. Two of the six families are tuned variants.
4. **The registry is the source of truth.** Serving doesn't know versions;
   it asks the registry for `production`.
5. **Monitoring closes the loop.** Drift fires retraining automatically.
6. **One Makefile, one workflow.** Every operation is `make <target>`.

---

## Where to read next

| For | See |
|---|---|
| How to run it | `README.md` |
| Day-to-day commands | `workflow.md` |
| Config reference | `documentation.md` § 1 |
| Pipeline stages | `documentation.md` § 2 |
| Airflow DAGs | `documentation.md` § 3 |
| Troubleshooting | `documentation.md` § 12 |