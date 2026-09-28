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

The system also:

- **Produces a full forward price sheet** (Task 1) — a cross-checked
  October forecast across the whole (generation × grade × storage × channel)
  grid
- **Evaluates bulk offers** (Task 2) against a policy engine — with a
  verdict, counter band, and binding floor derived from the model and
  recent actuals
- **Retrains and promotes** new models without human intervention when
  drift is detected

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
        ┌─────────────────────────────────────────┐
        │  Features (v2 contract — 19 columns)    │   data/processed/features.parquet
        │  static → calendar → segment → fallback │
        └────────┬────────────────────────────────┘
                 │  pipelines/features.py  (calls src/features/build.py)
                 ▼
        ┌─────────────────────────────────────────┐
        │  Tuning (closure engine only)           │
        │  Optuna + Hyperband per (pop × channel) │
        │  Checkpoint + content-addressed         │
        │  fingerprint (invalidates on input      │
        │  change)                                │
        │  Logs to MLflow skytek_pricing_tuning   │
        │  Writes data/processed/v2/              │
        │         tuned_params.json               │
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
        │  ─ feature-alignment check              │
        └────────┬────────────────────────────────┘
                 │  train >> route >> evaluate >> promote
                 │  (all four are tasks in the training DAG)
                 ▼
        ┌─────────────────┐
        │  MLflow         │   Registered models + aliases
        │  Model Registry │   skytek_pricing@production → vN
        └────────┬────────┘
                 │  loaded at API startup
                 ▼
        ┌─────────────────────────────────────────┐
        │  FastAPI serving                        │
        │  /health, /predict, /predict/batch,     │
        │  /forecast (Task 1), /offer (Task 2),   │
        │  /model-info, /metrics,                 │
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

### Feature layer (v2 contract)

Every stage of the pipeline — training, tuning, serving, and the Task 1 /
Task 2 forecast path — imports its feature list from a single module,
**`src/features/spec.py`**. Nothing else declares feature names. This is
what makes production and the analysis notebook byte-for-byte compatible.

```python
STATIC_FEATURES      = [age_months, log_launch_price, grade_ord,
                        storage_gb, ym_idx]                          # 5
CATEGORICAL_FEATURES = [generation, customer_type, gen_grade, channel_grade,
                        gen_storage, gen_customer, storage_appearance,
                        sale_country, color]                         # 9
SEGMENT_FEATURES     = [seg_prev_month_median, seg_roll_3m_median,
                        seg_roll_6m_median, seg_momentum_3m,
                        seg_slope_6m]                                # 5

FULL_FEATURES = STATIC + CATEGORICAL + SEGMENT                      # 19
```

**Guardrail — `assert_v2(features)`.** Called at every entry point. Any
v1-era column (`months_on_market`, `recent_price_30d`, `month_sin`, ...)
that leaks into a feature list fails loudly at import time rather than
silently degrading predictions.

**Target transform.** `log1p` in, `expm1` out — the same convention across
the notebook, the pipeline, and the API. (Earlier drafts used `log` /
`exp`, which added ~€1 of silent bias to every prediction.)

**Cold-start fallback.** `add_segment_dynamics` may leave NaN in the
earliest rows of a segment's history (before a prior month exists to draw
from). `fill_level_features` closes that gap using a strictly
backward-looking hierarchical chain:

```
exact segment → gen+grade+customer → gen+grade → gen → global
```

Relaxed in stages if needed, with a documented warm-up compromise for the
very first rows in the dataset. `assert_no_nan` guarantees no NaN reaches
the models.

**Modules:**

| File | Role |
|---|---|
| `src/features/spec.py` | Canonical 19-feature list; `assert_v2`; `V1_FORBIDDEN`; `SEG_KEYS`; `GRADE_ORDER` |
| `src/features/build.py` | Orchestrator: `add_static_features` → `add_calendar_features` → `add_segment_dynamics` → `fill_level_features` → `log_price` |
| `src/features/static.py` | Identity, age, launch-price, interaction features; normalises `grade`/`appearance` |
| `src/features/calendar.py` | Cyclic encodings (optional; `USE_CALENDAR_FEATURES=False`) |
| `src/features/segment_dynamics.py` | `add_segment_dynamics` (horizon-aware) + `fill_level_features` + `assert_no_nan` |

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
train on `sale_date ≤ T`, score on `[T + horizon, T + horizon + 1)`.
Metrics in EUR space: MAE, RMSE, MAPE, bias, plus **overfit gap**
(val MAE vs train MAE, expressed as a relative percentage so populations
with very different price levels are comparable).

**Routing** (`src/routing/selector.py`): the router picks the family with
lowest backtest MAE per cell — never a rule, always from evidence. Cells
are keyed by `(generation, grade, storage_gb, customer_type)`, giving
129 routing entries in the current catalogue.

**Smearing correction (Duan's).** When the target is `log1p(price)`, the
correct inverse-of-expectation uses
`prediction = expm1(log_pred) × smearing` where
`smearing = mean(exp1m(log_pred + residual) / expm1(log_pred))`. The
current release uses `smearing = 1.0`, matching the notebook exactly.

**Bundle format** (`api/predictor.py`): each persisted model is a dict:

```python
{
  "family":          "RollingTrendRegression" | "CatBoost" | ...,
  "closure":         "rolling_ridge" | "rolling_catboost" | ...,
  "params":          {...},
  "model":           fitted estimator or None,
  "encoder":         SmoothedTargetEncoder or None,
  "feature_columns": list[str],   # exact column order for predict
  "num_cols":        list[str] | None,
  "cat_cols":        list[str] | None,
  "smearing":        float,
  "trained_at":      ISO,
  "n_train":         int,
  "metrics":         {...},
}
```

`bundle_predict(bundle, row)` dispatches on the family name and handles
`log1p` inversion internally. Family names arrive in either the notebook's
CamelCase form or the routing table's snake_case form — both are accepted.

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

`pipelines/tune_v2.py` runs **15 combos × 2 families = 30 studies** and
writes `data/processed/v2/tuned_params.json` incrementally (crash-safe).
Every trial is logged to MLflow as a nested run.

**Content-addressed checkpoint.** Alongside `tuned_params.json`, the
tuner writes `tuned_params.fingerprint.json` — a dict of SHA-256 hashes
of every tuning input (`features.parquet`, `spec.py`, `families.py`,
`backtest.py`, `tuning.py`) plus the key config values
(`horizon_months`, `min_train_months`, `n_trials`). On the next run, if
any hash differs, the whole checkpoint is invalidated and every study
re-runs. This prevents stale hyperparameters from silently surviving a
feature-pipeline change.

**Retry semantics.** A study is only considered "done" when its result is
a non-empty dict of params. A failure records `None` — which the next
run **retries**, rather than skipping forever.

---

### Registry and orchestration

**MLflow Tracking** records every training and tuning run.
**MLflow Model Registry** stores versioned models with aliases.

**Airflow** orchestrates four DAGs:

| DAG | Schedule | Purpose |
|---|---|---|
| `ingestion` | daily 06:00 | load → preprocess → features |
| `tuning` | weekly Sun 03:00 | 30 Optuna studies, checkpoint to `tuned_params.json` |
| `training` | weekly Mon 04:00 + drift-triggered | **train → route → evaluate → promote** |
| `inference_monitoring` | every 6 hours | prepare_windows → run_detection → branch → trigger_retrain or no_retrain |

**`route` is a task inside the training DAG**, not a separate stage. This
is why a single `make pipeline-full` regenerates both the routing table
**and** the conformal `q_hat`. The order is enforced by Airflow:

```python
train >> route >> evaluate >> promote
```

`route` reads `data/processed/v2/backtest_oos.parquet` (written by
`train`), computes residual quantiles per cell, and writes:

- `models/routing_table.json`
- `models/conformal_q.json`

**Closed-loop retraining.** `inference_monitoring` fires `training` via a
`TriggerDagRunOperator` when combined drift severity is `critical`. No
human in the loop.

The training DAG's `promote` task writes `models/promotion_state.json`
with a monotonically increasing `version` counter. The API's `/health`
reads it.

**Feature alignment check.** The last step of `train_v2.py` verifies that
every newly persisted bundle declares the v2 feature set (modulo
target-encoded columns). Any bundle that declares a v1-era column raises
and the DAG fails **before** promoting — the pipeline will not silently
ship a misaligned model.

---

### Serving layer

**FastAPI** exposes nine endpoints:

| Endpoint | Purpose |
|---|---|
| `GET  /health` | liveness + model version + counts + `n_legacy_bundles` |
| `POST /predict` | one prediction + conformal interval |
| `POST /predict/batch` | batch variant of `/predict` |
| `POST /forecast` | **Task 1** — full price sheet with recent-actuals cross-check and status |
| `POST /offer` | **Task 2** — four-way valuation + recommendation engine |
| `GET  /model-info` | model count, routing size, q_hat coverage, legacy-bundle list |
| `GET  /metrics` | Prometheus exposition (custom gauges) |
| `GET  /tuning-status` | checkpoint progress of the tuning sweep |
| `GET  /tuning-leaderboard` | MLflow-sourced leaderboard of studies |

**Model caching.** `Service.load()` runs once at startup via an `lru_cache`
singleton. Each container holds every bundle in RAM. Warm prediction
latency is ~4 ms.

**Feature row construction.** `Service._feature_row(...)` builds the
19-feature v2 row from the incoming request plus per-generation lookup
tables (`launch_map`, `release_map`, `country_mode`, `color_mode`) and
per-segment statistics (`segment_features`) derived once at startup from
`features.parquet`. Every field the model expects is populated.

**Transitional shim.** Bundles persisted before the v2 alignment
(identifiable by their `feature_columns` containing v1-era names such as
`months_on_market`, `recent_price_30d`, or `month_sin`) are still
loadable. The API synthesises the legacy columns on the fly so those
bundles keep serving. `/health` reports `n_legacy_bundles` so the
retrain backlog is visible. Once every bundle is v2-aligned, the shim is
a no-op.

**Recency guardrails.** Every prediction compares its output against
recent comparable sales. If the divergence exceeds the pipeline's review
threshold (`review.flag_if_divergence_from_recent_pct`, default 15 %), the
response has `flagged_for_review: true` and the caller is expected to
route for human approval.

---

### Task 1 — Forecast orchestration

`src/forecast/` mirrors the analysis notebook's Task 1 pipeline exactly:

| File | Role |
|---|---|
| `segment_stats.py` | `latest_segment_stats(base_df, as_of_month)` — recomputes the 5 segment features as of the last observed month (inference-time), as opposed to `add_segment_dynamics` which computes them horizon-shifted for training rows |
| `build_rows.py` | `build_forecast_rows(base_df, target_date, ...)` — the Cartesian grid (generation × storage × grade × channel), with the same hierarchical fallback chain the notebook uses |
| `forecast_table.py` | `build(month)` — routes each row via `Service.predict`, decorates with the conformal interval, joins with trailing 30-day recent-actuals stats, and computes `delta_pct` + `status` |

**Status values** (matching the notebook's review flag):

| Status | Condition |
|---|---|
| `OK` | Recent data sufficient, `abs(delta_pct) ≤ 15 %` |
| `Thin recent data` | Fewer than 20 recent sales in that segment |
| `Review — diverges from recent actuals` | `abs(delta_pct) > 15 %` |

The `POST /forecast` endpoint wraps `build()` and returns
`{month, summary: {n_cells, n_review, n_thin, n_ok}, rows: [...]}`.
All `NaN`/`inf` values are normalised to `null` before JSON encoding.

---

### Offer policy engine (Task 2)

`src/offer/recommender.py` — a pure function that takes an offer amount,
per-grade reference prices, a cost basis, and conformal interval bounds,
and returns a verdict with a counter range, a floor, and a rationale.

**Four-way valuation.** The engine compares the offer against four
independent references:

1. **Routed model total** — sum of the October predictions, with the
   conformal interval
2. **Recent 90-day median** — the segment's own trailing market price
3. **Naive age-decay continuation** — recent median projected forward at a
   configurable monthly rate
4. **Cost basis** — the acquisition cost per grade

**Review-adjusted fair value.** Flagged grades are priced off the recent
median; unflagged grades are priced off the model. This blends the
model's forward-looking view with market truth where the model isn't
confident.

**Decision ladder** (thresholds in `RecommendationConfig`):

| Decision | Condition |
|---|---|
| `ACCEPT` | `offer ≥ fair_value × accept_mult` |
| `COUNTER` | `offer ≥ floor_eur` |
| `CONDITIONAL` | `offer ≥ cost_total × cost_safety_mult` |
| `REJECT` | otherwise |

**Floor** = `max(cost × 1.10, recent_total × 0.97, fair_value × 0.95)`.
The **binding** constraint is reported so the reader knows *why* the
floor is where it is.

**Rounding.** All euro figures in the response are quantised to
`quantum_eur` (default €1,000) via an explicit `_q()` helper — never
`round(x, 1000)`, which is a no-op.

The engine is deterministic given the same inputs. Two runs of
`POST /offer` with the same body will return the same verdict.

---

### Monitoring layer

**Prometheus** scrapes `/metrics` from the API every 15 seconds and
pushes from **Pushgateway** (used by Airflow DAGs).

**Grafana** renders dashboards. Alerts (`alert_rules.yml`):

| Alert | Condition |
|---|---|
| `ApiDown` | `up{job="api"} == 0` for 2m |
| `HighPredictionLatency` | p95 > 1s for 5m |
| `DriftDetected` | drift score > 0.3 for 10m |

**Custom gauges exposed by the API:**

| Metric | Meaning |
|---|---|
| `skytek_models_loaded` | number of bundles the service has in memory |
| `skytek_routes` | routing-table size |
| `skytek_q_hat_segments` | conformal segments |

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
| Forecast (T1) | October price sheet vs. recent actuals — calls `POST /forecast` |
| Offer (T2) | Bulk-offer evaluation with the policy engine — calls `src.offer.recommender` |
| Drift | PSI chart vs. the reference window |
| Tuning | Interactive leaderboard, heatmap, hyperparameter scatter |

The dashboard reads `data/`, `models/`, and `configs/` from read-only bind
mounts, and calls the API over HTTP for live predictions. Task 1 and
Task 2 pages both delegate their math to the server so the dashboard and
the notebook produce identical numbers.

---

## Conformal prediction — how uncertainty is computed

**Key format.** `(generation, grade, storage_gb, customer_type)` — stored
as a pipe-delimited string `"11|Grade B|128|B2B"` in
`models/conformal_q.json`.

**Calibration.** `pipelines/route.py` computes per-cell absolute residuals
from `backtest_oos.parquet`, then a **recency-weighted quantile** with
exponential weights:

```
weight = 0.5 ** (age_months / half_life_months)
```

with `half_life_months = 3.0` by default. Old residuals are down-weighted
so the interval tracks the current regime.

**Interval at inference.** `Service.predict` looks up the cell's `q_hat`
and returns `[price - q, price + q]` — an absolute, symmetric band in
EUR.

**Not a joint interval.** The portfolio-level range reported in Task 2 is
the **sum of per-grade 80 % marginals** — labelled as an "indicative
range, not a joint 80 % interval" in the response. A proper joint
construction (bootstrap, Bonferroni, etc.) is a next-step improvement.

---

## Why this shape

1. **Small models, many of them.** 90 segment models beat one global model.
2. **One feature contract.** A single `spec.py` imported by training,
   tuning, serving, and the notebook eliminates the schema-drift class of
   bugs at the root.
3. **Uncertainty is mandatory.** Conformal intervals are the cheapest
   calibrated uncertainty you can attach to a non-probabilistic model.
4. **Tuning is a first-class step.** 30 studies logged to MLflow, output
   consumed by training, protected by a content-addressed fingerprint.
5. **The registry is the source of truth.** Serving doesn't know versions;
   it asks the registry for `production`.
6. **Monitoring closes the loop.** Drift fires retraining automatically.
7. **Task 1 and Task 2 live in the API.** The dashboard and the notebook
   are pure consumers — no math duplication, no drift between environments.
8. **One Makefile, one workflow.** Every operation is `make <target>`.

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