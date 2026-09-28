#!/usr/bin/env python
# coding: utf-8

# # Skytek Edge — October 2026 Pricing Model
# 
# **Prepared for:** technical interview
# **Purpose:** Answer two questions:
# 1. *Task 1* — What can we expect to sell Gen 8 / 10 / 11 Skytek Edge devices for in October 2026?
# 2. *Task 2* — Should we accept Neptune's €370,000 offer for 1,000 Gen 11 128GB devices
#    (100 Grade A, 300 Grade B, 600 Grade C) for October delivery?
# 
# ---
# 

# ## Executive summary
# 
# ### The problem
# 
# Skytek Edge pricing today has two concrete gaps that this work had to close:
# 
# 1. **No forward-looking price.** We can tell what Gen 8 / 10 / 11 devices
#    *sold for* in the past, but we have no defensible view of what they
#    will sell for in future (e.g., **October 2026**). That means every B2B negotiation —
#    like Neptune's offer — is priced off gut feel or a trailing median,
#    not off a model.
# 
# 2. **A live pricing decision with no numeric answer.** Neptune has
#    offered **€370,000** for `1,000 Gen 11 128GB devices (100 Grade A,
#    300 Grade B, 600 Grade C)` for October delivery. We cannot say
#    *accept*, *counter*, or *reject* without a fair-value estimate for
#    each grade, an honest read on how uncertain that estimate is, and a
#    sense of where the model might be wrong.
# 
# **Compounding both:** the data does not behave uniformly. Each generation
# has a **different observed history window** (Gen 8 is mid-life; Gen 11
# only appears from 2023), and several grade × channel segments are too
# thin to be modelled on their own. A single "one model fits all" approach
# would either overfit thin segments or average away real differences
# between generations.
# 
# ### The proposed solution
# 
# One explainable pricing system — **not eighteen black boxes** — with
# three concrete design choices:
# 
# **1. A small set of candidate models, chosen by out-of-sample evidence.**
# We train a compact grid of candidates (pooled CatBoost, per-generation
# CatBoost, regularised linear, and simple baselines) on `rolling
# 2-month-ahead backtests`. For every forecast segment we **automatically
# route to whichever candidate actually won that segment's own held-out
# MAE**. No segment is hand-assigned a model; the routing is data-driven
# and re-derived on every backtest refresh.
# 
# **2. A pooled default with three surgical overrides.**
# The workhorse is a single CatBoost trained on all three generations and
# both channels (`AllGen × Combined`) — because individual segments are
# too thin to reliably train their own model. We only override it where
# the backtest proved the specialised model generalises better:
# 
# - **Gen 8 gets its own model** — its price curve behaves differently
#   from newer generations.
# - **Thin B2C cells use a regularised linear model** — CatBoost
#   overfits when there are only a few thousand rows.
# - **Gen 11 Grade B uses a grade-restricted model** — the only case
#   where isolating a grade in training genuinely helped, and it directly
#   affects how we price the Neptune offer.
# 
# **3. Two safety nets on every forecast.**
# - A **conformal prediction interval** (80%) reports uncertainty
#   alongside every point estimate, so the business never sees a single
#   number without a range.
# - A **divergence flag** automatically marks any cell whose routed
#   forecast diverges materially from recent actuals, so a human reviews
#   it before it hits a price sheet.
# 
# **How the pricing system answers the brief:**
# - It is *one* system, documented as a routing rule — every moving part
#   is explainable in a slide.
# - It uses *simple models wherever simplicity is competitive* — the
#   routing rule is biased toward the simplest model within 5% of the
#   best MAE, so a marginally-better CatBoost cannot beat a genuinely
#   competitive linear model by accident.
# - It reports uncertainty, not just a point.
# 
# ### Why this solution is feasible
# 
# Four reasons this is deliverable, not aspirational:
# 
# **1. It runs on data we already have.**
# The 627k-row transaction dataset (Gen 8 / 10 / 11, B2B + B2C, Grades
# A / B / C, Jan 2024 – Aug 2026) is sufficient to train, backtest, and
# calibrate every model in the pipeline. No new data collection, no
# external feeds, no vendor dependency.
# 
# **2. It is cheap to run and cheap to re-run.**
# The full grid is ~90 configurations (5 training populations × 3
# customer granularities × 6 model families). Training and backtesting
# completes in a single notebook run and produces an auditable leaderboard
# plus a routing table. Refreshing the forecast monthly is a matter of
# re-running the same pipeline on the latest data — no re-engineering.
# 
# **3. The safety nets make it defensible in a negotiation.**
# Conformal intervals and the divergence flag mean we can walk into a
# room with Neptune and say "here is the point estimate, here is the
# range, and here is the one place we do not fully trust the model." That
# is a far stronger position than quoting a single number and hoping it
# holds.
# 
# **4. It already produces an actionable answer for Neptune.**
# The system does not return a single number that we either accept or
# reject — it returns a **per-grade valuation, a portfolio total, and a
# review-adjusted fair value**, and it produces a **decision and a counter
# band dynamically** from those inputs. The recommendation is derived, not
# asserted: it moves automatically when the forecast changes, when recent
# actuals shift, when cost basis updates, or when the review flags change
# which grades we fall back on.
# 
# Concretely, on the current run the system:
# 
# - values the portfolio on both the routed-model point forecast and on a
#   review-adjusted basis that falls back to recent actuals for any grade
#   the model disagrees with,
# - compares the offer against three independent references — the routed
#   forecast, the trailing recent actuals, and a model-free naive-decay
#   continuation — so no single reference can drive the decision alone,
# - produces a **counter band** anchored on review-adjusted fair value and
#   a **floor** that is the strictest of three constraints (cost basis,
#   recent market, fair value),
# - and outputs an **accept / counter / conditional / reject** decision
#   with the reasoning attached.
# 
#   ---
# 

# ## 1. Configuration
# 
# Everything tunable lives in this single cell so that the rest of the notebook
# reads as pure logic.

# In[1]:


import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ---------------------------------------------------------------------------
# Data path
# ---------------------------------------------------------------------------
DATASET_PATH = Path("../data/notebook/raw/dataset2026.parquet")   # adjust to your environment

# ---------------------------------------------------------------------------
# Business scope — deliberately narrow
# ---------------------------------------------------------------------------
# We only model the three generations the business actually asked about.
# Older generations (1–7, 9) are legacy SKUs that would distort the pooled
# training statistics if included, and they are never forecast or offered on.
TARGET_GENERATIONS = [8, 10, 11]
TARGET_GRADES      = ["Grade A", "Grade B", "Grade C"]

# ---------------------------------------------------------------------------
# Forecast timing
# ---------------------------------------------------------------------------
# Last month of real transactions in the dataset vs. the month we are pricing.
# The gap is exactly the forecast horizon the whole notebook is built around.
LAST_DATA_MONTH   = pd.Timestamp("2026-08-30")
FORECAST_MONTH    = pd.Timestamp("2026-10-01")
FORECAST_HORIZON_MONTHS = 2

# ---------------------------------------------------------------------------
# Neptune offer (Task 2)
# ---------------------------------------------------------------------------
NEPTUNE_OFFER_EUR   = 370_000
NEPTUNE_QTY         = {"Grade A": 100, "Grade B": 300, "Grade C": 600}
NEPTUNE_GENERATION  = 11
NEPTUNE_STORAGE     = 128
NEPTUNE_CUSTOMER    = "B2B"

# ---------------------------------------------------------------------------
# Training populations
# ---------------------------------------------------------------------------
# Each entry describes a training population. The backtest grid will train one
# model per (population × family). The routing step (§10) then picks, for each
# forecast segment, whichever trained model scored best on that segment's own
# held-out backtest rows.
#
# We include only the populations that are *worth trying*:
#   - The four base population slices (Gen8 / Gen10 / Gen11 / AllGen) at each
#     customer granularity. These cover the obvious "own-generation" vs. "pooled"
#     trade-off.
#   - One grade-restricted variant: gen11_B, isolated to Gen 11 Grade B.
#     Previous backtests (see §9 commentary) showed that this is the *only*
#     grade-restricted population that beats its pooled alternatives on
#     out-of-sample MAE. The other grade-restricted populations (A, C, AB, AC,
#     BC, ABC) were tested and lost; we do not carry them into the delivered
#     pipeline because they only add maintenance surface.
GENERATION_SETS = {
    "Gen8":    {"gens": [8],         "grades": None},   # all grades, Gen 8 only
    "Gen10":   {"gens": [10],        "grades": None},   # all grades, Gen 10 only
    "Gen11":   {"gens": [11],        "grades": None},   # all grades, Gen 11 only
    "AllGen":  {"gens": [8, 10, 11], "grades": None},   # pooled across the three
    "gen11_B": {"gens": [11],        "grades": ["Grade B"]},   # grade-restricted
}

CUSTOMER_SETS = {
    "B2B":      ["B2B"],
    "B2C":      ["B2C"],
    "Combined": ["B2B", "B2C"],
}

# ---------------------------------------------------------------------------
# Routing policy
# ---------------------------------------------------------------------------
# When we pick a model for a forecast segment, we allow any model within this
# percentage of the best MAE to compete — and among those, we pick the simplest
# family. This prevents a marginally-better CatBoost from beating a genuinely
# competitive linear model when the CatBoost gain is within noise.
SIMPLICITY_TOLERANCE_PCT = 5.0

# ---------------------------------------------------------------------------
# Conformal prediction
# ---------------------------------------------------------------------------
# What it means: we want the interval to contain the true price 80% of the time on out-of-sample data.
CONFORMAL_TARGET_COVERAGE = 0.80    # 80% confidence prediction intervals
# we use the last 3 months of held-out data to measure how wrong the model has recently been.
CONFORMAL_CALIB_MONTHS    = 3       # calibration window length
# when we compute the residual quantile inside the calibration window, 
# we weight recent residuals more heavily than old ones. 
# A residual from 2 months ago counts half as much as one from today; 
# a residual from 4 months ago counts a quarter as much; and so on.
# The calibration window is only 3 months long, but even inside that 
# window the model's error is not stationary. Price dynamics for new-generation
# devices change quickly; a residual from 3 months ago is a less honest
# predictor of next month's error than a residual from last week.
# without recency weighting, a model that was well-calibrated 3 months ago but has 
# drifted gets intervals that are too tight — the business trusts a number the 
# model no longer deserves to be trusted on.
CONFORMAL_HALF_LIFE_MONTHS = 2.0    # recency weighting for calibration rows

print(f"Forecast horizon: {FORECAST_HORIZON_MONTHS} months "
      f"({LAST_DATA_MONTH.date()} → {FORECAST_MONTH.date()})")
print(f"Generations modelled: {TARGET_GENERATIONS}")
print(f"Training populations: {list(GENERATION_SETS)}")
print(f"Customer granularity: {list(CUSTOMER_SETS)}")


# ## 1.1 Artifact storage
# 
# Every meaningful thing this notebook produces — raw data, cleaned data, the
# feature-engineered dataset, every figure, the full backtest leaderboard, every
# model this pipeline actually fits, the routing and conformal tables, and the
# final forecasts — is written to `./artifacts/` as it is produced. Nothing is
# held only in memory. The intent is that any of the following can be done
# *without re-running this whole notebook*:
# 
# - reload the cleaned or feature-engineered dataset to try a new idea,
# - reload a specific production model (e.g. `production_Gen11_GradeB_B2B`) to
#   score a new batch of listings,
# - reload the routing table and conformal intervals to build next month's
#   forecast once fresh data lands,
# - open any figure as a standalone, shareable HTML file,
# - hand `./artifacts/` to a colleague as a complete, self-contained record of
#   this run.
# 
# Rule-based baselines (Naive Decay, Recent Median) have no fitted model object
# by construction — that shows up as `None` where a model would otherwise be
# saved, and is recorded, not silently skipped.
# 

# In[2]:


import json
import joblib

ARTIFACTS_DIR = Path("./artifacts")
ARTIFACT_SUBDIRS = ["raw", "cleaned", "features", "figures", "tables", "models", "predictions"]
for _sub in ARTIFACT_SUBDIRS:
    (ARTIFACTS_DIR / _sub).mkdir(parents=True, exist_ok=True)


def save_df(df: pd.DataFrame, name: str, subdir: str = "tables") -> "Path":
    """Save a DataFrame as parquet (primary, compact, type-preserving) and
    CSV (human-readable, opens anywhere). Falls back to CSV-only if no
    parquet engine (pyarrow/fastparquet) is installed."""
    path_parquet = ARTIFACTS_DIR / subdir / f"{name}.parquet"
    path_csv     = ARTIFACTS_DIR / subdir / f"{name}.csv"
    try:
        df.to_parquet(path_parquet, index=False)
    except Exception as e:
        print(f"  [save_df] parquet unavailable for '{name}' ({e}); saving CSV only")
    df.to_csv(path_csv, index=False)
    return path_parquet


def save_fig(fig, name: str) -> "Path":
    """Save a Plotly figure as interactive HTML (always) and static PNG
    (only if the optional `kaleido` package is installed)."""
    path_html = ARTIFACTS_DIR / "figures" / f"{name}.html"
    fig.write_html(path_html, include_plotlyjs="cdn")
    try:
        fig.write_image(ARTIFACTS_DIR / "figures" / f"{name}.png", scale=2)
    except Exception as e:
        print(f"  [save_fig] static PNG export unavailable for '{name}' ({e}); HTML saved")
    return path_html


def save_model(model, name: str, subdir: str = "models"):
    """Persist any fitted model / object with joblib. Returns None (and
    saves nothing) if `model` is None -- e.g. a rule-based baseline with no
    fitted object to persist. That is an expected, valid outcome."""
    if model is None:
        return None
    path = ARTIFACTS_DIR / subdir / f"{name}.joblib"
    joblib.dump(model, path)
    return path


def save_json(obj, name: str, subdir: str = "tables") -> "Path":
    """Save any JSON-serialisable object (dicts of metrics, config, etc.)."""
    path = ARTIFACTS_DIR / subdir / f"{name}.json"
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    return path


print(f"Artifacts will be written under: {ARTIFACTS_DIR.resolve()}")
print(f"Subfolders: {ARTIFACT_SUBDIRS}")


# ## 2. Data understanding
# 
# Before touching anything, we look at the raw file as delivered. The most
# important thing to establish here is the **per-generation coverage** — each
# generation has a different start/end date in the data, and this matters
# directly for how the models generalise.

# In[3]:


raw = pd.read_parquet(DATASET_PATH)

print(f"Raw dataset: {raw.shape[0]:,} rows × {raw.shape[1]} columns")
print(f"Missing values: {(raw.isna().sum().sum()):,} cells")
print()

# A quick sanity check of date coverage at the dataset level.
raw["sale_date"]    = pd.to_datetime(raw["sale_date"])
raw["release_date"] = pd.to_datetime(raw["release_date"])
print(f"Sale dates covered : {raw.sale_date.min().date()}  →  {raw.sale_date.max().date()}")
print(f"Release dates      : {raw.release_date.min().date()}  →  {raw.release_date.max().date()}")

save_df(raw, "01_raw_dataset", "raw")


# ### 2.1 Per-generation coverage — *each generation has a different history*
# 
# This is the single most important diagnostic before modelling. Gen 8 was
# released long before the dataset begins, so we see it mid-life. Gen 11 only
# starts in 2023, so its observed history is short. If we pooled them blindly,
# the `age` axis would mix together very different parts of the product life
# cycle.
# 
# `The takeaway` drives §6 and §7: **we treat each generation separately or pooled
# depending on what the backtest prefers**, rather than assuming one is right.

# In[4]:


gen_extract = raw.product_name.astype(str).str.extract(r"Gen(\d+)")[0].astype("Int64")
raw["generation"] = gen_extract

coverage = (raw[raw.generation.isin(TARGET_GENERATIONS)]
              .groupby("generation")
              .agg(n_transactions =("total_price", "size"),
                   first_sale     =("sale_date", "min"),
                   last_sale      =("sale_date", "max"),
                   release_date   =("release_date", "min"))
              .reset_index())
coverage["observed_days"]    = (coverage.last_sale - coverage.first_sale).dt.days
coverage["months_on_market"] = ((coverage.last_sale - coverage.release_date).dt.days / 30.44).round(1)

print("Per-generation coverage in the dataset:")
print(coverage.to_string(index=False))
print()
print("Interpretation: each generation is observed over a different window. "
      "Gen 11's observed life is much shorter than Gen 8's, which is why "
      "pooling trades off data volume against heterogeneity.")

fig = px.bar(coverage, x="generation", y="observed_days",
             text=coverage["months_on_market"].astype(str) + " mo",
             title="Observed coverage per generation (days between first and last sale)")
fig.update_xaxes(type="category", title="Generation")
fig.update_yaxes(title="Observed days in dataset")
fig.show()
save_fig(fig, "02b_generation_coverage")


# ### 2.2 Target distribution
# 
# Transaction prices are right-skewed (a few high-end configurations command a
# premium). We will model `log1p(price)` rather than raw price for three reasons:
# it makes the distribution closer to symmetric, it keeps predictions positive
# by construction, and additive effects in log-space correspond to *percentage*
# effects in price-space — which is how the business talks about depreciation.
# 
# `log1p(x)` is `log(1+x)` and `expm1(y)` is `exp(y)−1`. They are mathematically the same transform as log and exp, just shifted by `1` so that `zero` maps to `zero` instead of `−infinity`, and so that very small values don't lose floating-point precision. We use log1p on the way in because our data genuinely contains €0 rows, and we invert with expm1 (never plain exp) because using the wrong inverse would silently add ~€1 to every prediction. The rule is simple: match the pair — log1p in, expm1 out; log in, exp out.

# In[5]:


fig = make_subplots(rows=1, cols=2,
                    subplot_titles=("Raw price (EUR)", "log1p(price)"))
fig.add_trace(go.Histogram(x=raw.total_price, nbinsx=60,
                            marker_color="#1f3a6e", name="raw"), row=1, col=1)
fig.add_trace(go.Histogram(x=np.log1p(raw.total_price.clip(lower=0)), nbinsx=60,
                            marker_color="#5a7bc4", name="log"), row=1, col=2)
fig.update_layout(height=380, showlegend=False,
                  title="Price distribution — raw and log-transformed")
fig.show()
save_fig(fig, "02_price_distribution_raw_log")

print("Raw price summary:")
print(raw.total_price.describe().round(2).to_string())
print()
print(f"Rows with total_price <= 0 : {(raw.total_price <= 0).sum():,}")


# ## 3. Data preparation
# 
# Deliberately lightweight, per the brief. We only do what actually affects the
# modelling. Every dropped row is counted and printed so the amount of data loss
# is visible rather than silent.

# In[ ]:


_PRODUCT_PATTERN = re.compile(r"^\s*Skytek\s+Edge\s+Gen(?P<gen>\d+)\s+(?P<storage>\d+)\s*GB\s*$")

def parse_product_name(series: pd.Series) -> pd.DataFrame:
    """Extract generation and storage (GB) from the free-text product_name.
    Rows that don't match the expected pattern surface as NaN rather than being
    silently misassigned."""
    extracted = series.astype("string").str.strip().str.extract(_PRODUCT_PATTERN)
    return pd.DataFrame({
        "generation": pd.to_numeric(extracted["gen"],     errors="coerce").astype("Int64"),
        "storage_gb": pd.to_numeric(extracted["storage"], errors="coerce").astype("Int64"),
    })


def inspect_and_trim_price_tails(frame: pd.DataFrame,
                                  drop_if_refund_like: bool = True,
                                  refund_zero_cost_fraction: float = 0.5) -> pd.DataFrame:
    """
    Inspect the extreme 1% tails of `total_price` before deciding what to do.

    Why this matters:
      - The bottom 1% of prices are often refunds, warranty replacements, or
        cancelled orders. If a large share of them have total_cost == 0, they
        are almost certainly not real sales and they poison every median,
        rolling slope, and MAE calculation downstream.
      - The top 1% are almost always genuine high-end configurations. Deleting
        them would systematically under-price the exact devices Neptune is
        asking us to sell, so we never drop the top tail.

    We only drop the bottom tail if the diagnostics say it looks like refunds.
    """
    out = frame.copy()
    if len(out) < 100:
        print("  tail inspection skipped (fewer than 100 rows)")
        return out

    q01 = out.total_price.quantile(0.01)
    q99 = out.total_price.quantile(0.99)
    bottom = out[out.total_price <= q01]
    top    = out[out.total_price >= q99]

    print("\n  --- price-tail inspection ---")
    print(f"  bottom-1% cutoff       : EUR {q01:,.2f}   (n={len(bottom):,})")
    print(f"  bottom-1% median cost  : EUR {bottom.total_cost.median():,.2f}")
    print(f"  bottom-1% zero-cost    : {(bottom.total_cost == 0).mean():.1%}")
    print(f"  top-1% cutoff          : EUR {q99:,.2f}   (n={len(top):,})")
    print(f"  top-1% median cost     : EUR {top.total_cost.median():,.2f}")

    bottom_zero_cost_frac = (bottom.total_cost == 0).mean()
    bottom_looks_like_refunds = bottom_zero_cost_frac >= refund_zero_cost_fraction

    if bottom_looks_like_refunds:
        print(f"  → bottom-1% classified as REFUNDS "
              f"(zero-cost {bottom_zero_cost_frac:.1%})")
    else:
        print(f"  → bottom-1% classified as REAL "
              f"(zero-cost {bottom_zero_cost_frac:.1%})")
    print("  → top-1% classified as REAL — NOT dropping")

    if drop_if_refund_like and bottom_looks_like_refunds:
        print(f"  dropping {len(bottom):,} bottom-1% rows")
        out = out[out.total_price > q01].reset_index(drop=True)

    return out


def clean_and_prepare(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Minimal, documented cleaning.
    Every drop is counted and printed so data loss is visible, not silent.
    """
    out = frame.copy()
    n0 = len(out)

    # ---- parse the product name into structured fields ------------------
    parsed = parse_product_name(out["product_name"])
    out["generation"] = parsed["generation"]
    out["storage_gb"] = parsed["storage_gb"]
    unparsed = out["generation"].isna().sum()
    if unparsed:
        print(f"  dropping {unparsed} rows with unparseable product_name")
        out = out[out["generation"].notna()]

    # after parse_product_name / before tail trim

    # 1. Deduplication on the natural key (matches production)
    n_before = len(out)
    key = ["product_name", "sale_date", "storage_gb",
        "customer_type", "total_price", "appearance"]
    out = out.drop_duplicates(subset=key)
    print(f"  deduplicated: {n_before - len(out):,} rows removed")

    # 2. Contract assertion at the end of clean_and_prepare
    assert out["appearance"].isin({"Grade A", "Grade B", "Grade C"}).all()
    assert out["customer_type"].isin({"B2B", "B2C"}).all()
    assert (out["total_price"] > 0).all()
    assert out["storage_gb"].notna().all()

    # ---- drop non-positive prices (cannot be genuine sales) -------------
    n_price = (out.total_price <= 0).sum()
    if n_price:
        print(f"  dropping {n_price} rows with total_price <= 0")
        out = out[out.total_price > 0]

    # ---- standardise types ----------------------------------------------
    out["generation"]  = out["generation"].astype(int)
    out["storage_gb"]  = out["storage_gb"].astype(int)
    out["sale_date"]   = pd.to_datetime(out["sale_date"])
    out["release_date"] = pd.to_datetime(out["release_date"])
    out["sale_month"]  = out["sale_date"].values.astype("datetime64[M]")
    out["customer_type"] = out["customer_type"].astype("category")
    out["appearance"]    = out["appearance"].astype("category")
    out["is_b2b"]        = (out["customer_type"] == "B2B").astype(int)

    # ---- enforce a known grade ordering (defensive) ordinal encoding ----------------------
    GRADE_ORDER = {"Grade A": 0, "Grade B": 1, "Grade C": 2}
    out["grade_ord"] = out["appearance"].map(GRADE_ORDER).astype("Int64")

    # ---- inspect price tails (§3.1) -------------------------------------
    out = inspect_and_trim_price_tails(out)

    print(f"  {n0:,} → {len(out):,} rows retained ({len(out)/n0:.1%})")
    return out.reset_index(drop=True)


# In[7]:


print("Cleaning raw data...")
d = clean_and_prepare(raw)

# Restrict to the three generations in scope. Everything downstream sees only
# these three, so `AllGen` is unambiguous.
d = d[d.generation.isin(TARGET_GENERATIONS)].reset_index(drop=True)
print(f"\nModelling population (gens {TARGET_GENERATIONS}): {len(d):,} rows")

d.head(3)

save_df(d, "03_cleaned_transactions", "cleaned")


# In[ ]:





# ## 4. Feature engineering
# 
# Four groups of features, plus the target transform. Each one earns its place;
# nothing is added "because we can", and every stage of the pipeline (training, backtest,
# forecast) calls the same three functions so the inputs can't drift apart.
# 
# ### 4.1 Static identity features — `add_static_features`
# 
# Per-row features that depend only on the device and its sale:
# 
# - `log_launch_price` — `log1p(launch_price)`. The model works in log(price)
#   space, so the input is logged too. Kept because we see a clear
#   premium-tier composition shift over the age range.
# - `age_months` — `(sale_date − release_date).days / 30.44`. Continuous, not
#   bucketed, so the trees can split at whatever boundary the data wants.
# - `ym_idx` — integer months since the dataset begins
#   (`(year − min.year)·12 + (month − min.month)`). Captures calendar-time
#   trend without a per-month dummy.
# 
# Categoricals cast to `pd.Categorical` so CatBoost treats them as
# categoricals, not strings:
# 
# - `sale_country`, `color`
# 
# ### 4.2 Composition features — `add_static_features` (continued)
# 
# Three string-interaction columns target the residual "wiggle" in the age
# curve that the identity features alone leave behind:
# 
# - `ym_idx` — calendar-time composition (also listed above; it's the trend
#   anchor for everything else).
# - `sale_country` — the `FRA` share of sales roughly triples across the age
#   range, and country price levels differ. Without this feature the model
#   conflates "older device" with "sold in France".
# - `color` — a smaller but real composition shift.
# 
# Five categorical interaction strings let the trees pick up cross-feature
# effects without an explosion of dummy columns:
# 
# - `gen_grade`, `channel_grade`, `gen_storage`, `gen_customer`,
#   `storage_appearance`
# 
# CatBoost handles these as high-cardinality categoricals natively — no target
# encoding, no one-hot blow-up.
# 
# ### 4.3 Segment-recency features — `add_segment_dynamics`
# 
# Rolling and previous-month medians plus a short-term slope, computed per
# segment and **horizon-aware**.
# 
# **Segment definition.** `SEG_KEYS = [generation, storage_gb, grade_ord,
# customer_type]`. All four are needed — `generation` alone conflates price
# tiers that move independently.
# 
# **Horizon-aware.** For a row dated month `M`, every `seg_*` feature is built
# strictly from data up to month `M − horizon`. `horizon=2` is the actual
# deployment gap (August data → October forecast); the default is `1` and is
# overridable per call. Using the same `horizon` in training, backtest, and
# forecast is what makes training-time inputs line up with what the model
# actually receives at forecast time.
# 
# Features produced (all lagged by `horizon`):
# 
# | Feature | Definition |
# |---|---|
# | `seg_prev_month_median` | segment median in month `M − horizon` |
# | `seg_roll_3m_median` | 3-month rolling median, ending at `M − horizon` |
# | `seg_roll_6m_median` | 6-month rolling median, ending at `M − horizon` |
# | `seg_momentum_3m` | `roll_3m / roll_6m − 1` |
# | `seg_slope_6m` | mean month-over-month `Δlog(median)` over the 6 months ending at `M − horizon` (min 3 observations) |
# 
# **Cold-start fallback.** Brand-new segments have no prior history, so the
# three medians fall back to the segment's overall median (computed on the
# full frame), and `seg_momentum_3m` / `seg_slope_6m` fall back to `0`.
# CatBoost would tolerate NaN here; linear models would not, so we fill
# deterministically.
# 
# The five `seg_*` features describe each market segment (e.g. Gen-11 / 128 GB / Grade B / B2B) in two ways: 
# 
# - The **three medians** (`seg_prev_month_median, seg_roll_3m_median, seg_roll_6m_median`) say where the segment's price is right now — its current level; 
# - And the **two trend features** (`seg_momentum_3m, seg_slope_6m`) say which way and how fast it's moving — the arrow, not just the snapshot. 
# 
# We need both: a level alone predicts October looks like August and misses every trend, while a direction alone has no starting point to apply. Together they let the model forecast forward — start here, move this much, arrive there. Both trend features are deliberately unitless and in log space (so one learned rule works for a $200 phone and a $2000 phone) and horizon-aware (so training inputs match what production actually has at forecast time).
# 
# ### 4.4 Calendar features — `add_calendar_features` (available, disabled)
# 
# `year`, `month`, `dow`, `week`, plus cyclic encodings (`month_sin/cos`,
# `dow_sin/cos`) and a linear `trend_idx`.
# 
# Disabled in the model feature set by default. `ym_idx` already captures the
# calendar-time trend, and month-sin/cos gave no measurable improvement in
# backtest while adding extrapolation risk for out-of-window months. The
# function stays in the codebase so the ablation is reproducible.
# 
# ### 4.5 Target transform
# 
# `log_price = log(total_price)`. All model fitting and conformal residual
# computation happen in log space; the API and the price sheet exponentiate
# back to dollars at the boundary.
# 
# ### 4.6 Entry point
# 
# The pipeline calls the three functions in order, then writes the engineered
# frame to `data/processed/features.parquet` (or the v2 equivalent) via
# `save_df(..., "04_feature_engineered_dataset", "features")`:
# 
# ```python
# MIN_DATE = d.sale_date.min()
# d = add_static_features(d, MIN_DATE)
# d = add_calendar_features(d, MIN_DATE)
# d["log_price"] = np.log(d.total_price)

# ## 4. Feature engineering
# 
# Three groups of features. Each one earns its place; nothing is added "because
# we can".
# 
# **1. Static identity features.** `Generation`, `storage`, `grade`, `customer type`,
#    `launch price`, `device age`, plus categorical interactions that let the tree
#    models pick up `cross-feature` effects without an explosion of dummy columns.
# 
# **2. Composition features.** Two features directly target the "wiggle" in the
#    age curve.
#    - `ym_idx` — `integer months since the dataset begins`. This captures
#      calendar-time effects. 
#    - `sale_country` — the `FRA` share of sales roughly triples across the age
#      range, and country price levels differ. Without this feature, the model
#      conflates "older device" with "sold in France".
#    - `color` — a smaller but real composition shift.
# 
# **3. Segment-recency features.** `Rolling and previous-month medians` plus a
#    `short-term slope`, computed *per segment* and *horizon-aware*. "Horizon-aware"
#    means: for a row dated month M, the segment statistics are computed strictly
#    from data up to month M − horizon, using the same horizon everywhere (train,
#    backtest, forecast). This is what makes the model's training-time inputs
#    line up with what it will actually receive at forecast time.

# In[8]:


def add_static_features(frame: pd.DataFrame, min_date: pd.Timestamp) -> pd.DataFrame:
    """Identity + composition features. Nothing here depends on the target,
    so there is no leakage risk."""
    out = frame.copy()

    # Log of launch price — the model works in log(price) space, so log the
    # input too. Kept because we saw a clear premium-tier composition shift.
    out["log_launch_price"] = np.log1p(out["launch_price"])

    # Age in months since release, as a continuous feature.
    # Not 30 or 31 because months aren't equal length; 
    # 30.44 is the long-run average, so it's unbiased across the whole dataset. 
    # 365.2425 (not 365.25) because the Gregorian leap rules — every 4th year, 
    # except every 100th, except every 400th — give 97 leap years per 400, not 100.
    out["age_months"] = (out["sale_date"] - out["release_date"]).dt.days / 30.44

    # Calendar-time index (integer months since the dataset begins).
    # This feature is just "which month is it, counted from the beginning." 
    # Monotonic, integer, no cyclical wrapping — the tree can use it as a trend axis.
    out["ym_idx"] = (out.sale_date.dt.year - min_date.year) * 12 + \
                    (out.sale_date.dt.month - min_date.month)

    # Categorical interaction strings. These let CatBoost learn
    # generation × grade, generation × storage, etc. without extra columns.
    out["gen_grade"]          = out.generation.astype(str) + "_" + out.appearance.astype(str)
    out["channel_grade"]      = out.customer_type.astype(str) + "_" + out.appearance.astype(str)
    out["gen_storage"]        = out.generation.astype(str) + "_" + out.storage_gb.astype(str)
    out["gen_customer"]       = out.generation.astype(str) + "_" + out.customer_type.astype(str)
    out["storage_appearance"] = out.storage_gb.astype(str) + "_" + out.appearance.astype(str)

    # Ensure categorical typing for the two new composition features so that
    # CatBoost treats them as categoricals, not strings.
    out["sale_country"] = out["sale_country"].astype("category")
    out["color"]        = out["color"].astype("category")

    return out


def add_calendar_features(frame: pd.DataFrame, min_date: pd.Timestamp) -> pd.DataFrame:
    """Cyclic calendar encodings. Whether these earn their keep is decided in
    §5 — by default we disable them in the model feature set because `ym_idx`
    already captures the trend, and adding month-sin/cos gave no measurable
    improvement while adding extrapolation risk for out-of-window months."""
    out = frame.copy()
    out["year"]      = out.sale_date.dt.year # calendar year
    out["month"]     = out.sale_date.dt.month # calendar month (1–12)
    out["dow"]       = out.sale_date.dt.dayofweek # day of week (0=Mon, 6=Sun)
    out["week"]      = out.sale_date.dt.isocalendar().week.astype(int) # week of year (1–53)
    out["month_sin"] = np.sin(2 * np.pi * out.month / 12) # cyclical encoding of month (Jan=0, Dec≈0)
    out["month_cos"] = np.cos(2 * np.pi * out.month / 12) # cyclical encoding of month (Jan=1, Dec≈-1)
    out["dow_sin"]   = np.sin(2 * np.pi * out.dow   / 7) # cyclical encoding of day-of-week (Mon=0, Sun≈0)
    out["dow_cos"]   = np.cos(2 * np.pi * out.dow   / 7) # cyclical encoding of day-of-week (Mon=1, Sun≈-1)
    out["trend_idx"] = ((out.sale_date.dt.year - min_date.year) * 12
                        + (out.sale_date.dt.month - min_date.month)) # monotonic integer trend index (months since dataset start)
    return out


# In[9]:


import numpy as np
import pandas as pd


# ============================================================
# Point-in-time segment dynamics
# ============================================================

SEG_KEYS = [
    "generation",
    "storage_gb",
    "grade_ord",
    "customer_type",
]


def _is_missing(v) -> bool:
    """Return True for None, np.nan, pd.NA, and NaT."""
    if v is None:
        return True
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def add_segment_dynamics(
    frame: pd.DataFrame,
    horizon: int = 1,
) -> pd.DataFrame:
    """
    Build strictly point-in-time segment dynamics.

    For an observation in month M, all segment statistics are calculated
    only from observations available through M - horizon.

    IMPORTANT:
    No full-dataset fallback is used.

    A missing historical segment receives a hierarchical fallback based only
    on information available at the corresponding cutoff date:

        1. exact segment
        2. generation + grade + customer_type
        3. generation + grade
        4. generation
        5. global median

    Every fallback is calculated from data <= cutoff month, so it cannot
    introduce future information into a historical row.
    """

    if horizon < 0:
        raise ValueError("horizon must be >= 0")

    out = frame.copy()

    # ------------------------------------------------------------
    # Ensure month representation exists
    # ------------------------------------------------------------
    if "sale_month" not in out.columns:
        out["sale_month"] = out["sale_date"].dt.to_period("M").dt.to_timestamp()

    out["sale_month"] = pd.to_datetime(out["sale_month"])

    # ------------------------------------------------------------
    # Monthly median by exact segment
    # ------------------------------------------------------------
    seg_month = (
        out.groupby(
            SEG_KEYS + ["sale_month"],
            observed=True,
        )["total_price"]
        .median()
        .rename("median")
        .reset_index()
        .sort_values(SEG_KEYS + ["sale_month"])
    )

    # ------------------------------------------------------------
    # Horizon-aware features
    #
    # For month M:
    #   shift(horizon)
    # ensures the latest usable month is M - horizon.
    # ------------------------------------------------------------
    g = seg_month.groupby(SEG_KEYS, observed=True)["median"]

    seg_month["seg_prev_month_median"] = g.shift(horizon)

    seg_month["seg_roll_3m_median"] = g.transform(
        lambda s: s.shift(horizon)
                  .rolling(3, min_periods=1)
                  .median()
    )

    seg_month["seg_roll_6m_median"] = g.transform(
        lambda s: s.shift(horizon)
                  .rolling(6, min_periods=1)
                  .median()
    )

    seg_month["seg_momentum_3m"] = (
        seg_month["seg_roll_3m_median"]
        / seg_month["seg_roll_6m_median"]
        - 1.0
    )

    # ------------------------------------------------------------
    # Horizon-aware log-price slope
    # ------------------------------------------------------------
    seg_month["log_med"] = np.log(seg_month["median"].clip(lower=1e-9))

    seg_month["log_med_diff"] = (
        seg_month.groupby(SEG_KEYS, observed=True)["log_med"]
        .diff()
    )

    seg_month["seg_slope_6m"] = (
        seg_month.groupby(SEG_KEYS, observed=True)["log_med_diff"]
        .transform(
            lambda s:
                s.shift(horizon)
                 .rolling(6, min_periods=3)
                 .mean()
        )
    )

    seg_cols = [
        "seg_prev_month_median",
        "seg_roll_3m_median",
        "seg_roll_6m_median",
        "seg_momentum_3m",
        "seg_slope_6m",
    ]

    # ------------------------------------------------------------
    # Merge exact point-in-time features back to observations
    # ------------------------------------------------------------
    out = (
        out.drop(
            columns=[c for c in seg_cols if c in out.columns],
            errors="ignore",
        )
        .merge(
            seg_month[
                SEG_KEYS + ["sale_month"] + seg_cols
            ],
            on=SEG_KEYS + ["sale_month"],
            how="left",
        )
    )

    # ============================================================
    # LEAKAGE-SAFE HIERARCHICAL FALLBACK
    # ============================================================
    #
    # We cannot use:
    #
    #   out.groupby(SEG_KEYS)["total_price"].transform("median")
    #
    # because that would use future observations.
    #
    # Instead, for each target month M we calculate fallback statistics
    # using only observations with sale_month <= M - horizon.
    # ============================================================

    target_months = (
        out["sale_month"]
        .dropna()
        .drop_duplicates()
        .sort_values()
        .tolist()
    )

    # Work on a compact source table.
    source = out[
        SEG_KEYS + ["sale_month", "total_price"]
    ].copy()

    # ------------------------------------------------------------
    # Helper: build fallback medians at a particular cutoff.
    #
    # IMPORTANT: always return the same *shape* of dict, even when
    # there is no history before the cutoff. Downstream code indexes
    # into these keys unconditionally, so an empty dict would raise
    # KeyError on the earliest rows in the dataset.
    # ------------------------------------------------------------
    def cutoff_medians(cutoff_month):
        hist = source[source["sale_month"] <= cutoff_month]

        # Always the same shape, regardless of whether we have data.
        result = {
            "exact":              {},
            "gen_grade_customer": {},
            "gen_grade":          {},
            "generation":         {},
            "global":             np.nan,
        }

        if hist.empty:
            return result

        # Exact segment
        result["exact"] = (
            hist.groupby(SEG_KEYS, observed=True)["total_price"]
            .median()
            .to_dict()
        )

        # Generation + grade + customer
        keys_g_gc = ["generation", "grade_ord", "customer_type"]
        result["gen_grade_customer"] = (
            hist.groupby(keys_g_gc, observed=True)["total_price"]
            .median()
            .to_dict()
        )

        # Generation + grade
        keys_g_g = ["generation", "grade_ord"]
        result["gen_grade"] = (
            hist.groupby(keys_g_g, observed=True)["total_price"]
            .median()
            .to_dict()
        )

        # Generation
        result["generation"] = (
            hist.groupby(["generation"], observed=True)["total_price"]
            .median()
            .to_dict()
        )

        # Global historical median
        result["global"] = hist["total_price"].median()

        return result

    # ------------------------------------------------------------
    # Fill missing level features month-by-month
    # ------------------------------------------------------------
    level_cols = [
        "seg_prev_month_median",
        "seg_roll_3m_median",
        "seg_roll_6m_median",
    ]

    missing_mask = out[level_cols].isna().any(axis=1)

    if missing_mask.any():

        # Cache fallback statistics because several rows share
        # the same target month.
        fallback_cache = {}

        for idx in out.index[missing_mask]:

            target_month = out.at[idx, "sale_month"]

            # Information available to the model for this historical row.
            cutoff = (
                target_month
                - pd.DateOffset(months=horizon)
            )
            cutoff = cutoff.to_period("M").to_timestamp()

            if cutoff not in fallback_cache:
                fallback_cache[cutoff] = cutoff_medians(cutoff)

            fb = fallback_cache[cutoff]

            generation    = out.at[idx, "generation"]
            grade_ord     = out.at[idx, "grade_ord"]
            customer_type = out.at[idx, "customer_type"]
            storage_gb    = out.at[idx, "storage_gb"]

            exact_key = (
                generation,
                storage_gb,
                grade_ord,
                customer_type,
            )

            gen_grade_customer_key = (
                generation,
                grade_ord,
                customer_type,
            )

            gen_grade_key = (
                generation,
                grade_ord,
            )

            # Hierarchical fallback value.
            fallback_value = fb["exact"].get(exact_key)

            if _is_missing(fallback_value):
                fallback_value = fb["gen_grade_customer"].get(
                    gen_grade_customer_key
                )

            if _is_missing(fallback_value):
                fallback_value = fb["gen_grade"].get(
                    gen_grade_key
                )

            if _is_missing(fallback_value):
                fallback_value = fb["generation"].get(
                    generation
                )

            if _is_missing(fallback_value):
                fallback_value = fb["global"]

            # Fill only missing level features.
            # If even the global median is missing (earliest months
            # of the dataset), fallback_value is np.nan and the
            # assignment is a harmless no-op.
            if not _is_missing(fallback_value):
                for col in level_cols:
                    if pd.isna(out.at[idx, col]):
                        out.at[idx, col] = fallback_value

    # ------------------------------------------------------------
    # Trend features
    #
    # Zero is a deliberately neutral value for segments where
    # insufficient historical observations exist.
    #
    # NOTE: If the downstream model is CatBoost, consider leaving
    # these as NaN instead so the tree can distinguish "flat
    # momentum" from "no history". Move the fillna(0.0) into the
    # linear-model branch if you make that change.
    # ------------------------------------------------------------
    out["seg_momentum_3m"] = (
        out["seg_momentum_3m"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    out["seg_slope_6m"] = (
        out["seg_slope_6m"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    return out


# ============================================================
# Apply feature engineering
# ============================================================
#
# ORDER MATTERS:
#   1. Filter out €0 transactions FIRST, so that every
#      segment-level statistic below is computed on real prices.
#   2. Then build static / calendar / segment-dynamics features.
#   3. Then take log1p of the target.
#
# If the €0 rows are needed later (e.g. for a two-part model or
# for auditing), save the full frame to artifacts/raw/ before
# filtering.

MIN_DATE = d.sale_date.min()

# --- 1. Drop €0 transactions (returns / replacements / data issues) ---
n_before = len(d)
d = d[d.total_price > 0].copy()
# clean_and_prepare() already dropped total_price <= 0 rows.
# Assert it here so the invariant is explicit rather than implicit.
assert (d.total_price > 0).all(), (
    "Non-positive prices reached feature engineering — "
    "check clean_and_prepare()."
)

MIN_DATE = d.sale_date.min()

d = add_static_features(d, MIN_DATE)
d = add_calendar_features(d, MIN_DATE)
d = add_segment_dynamics(d, horizon=FORECAST_HORIZON_MONTHS)

d["log_price"] = np.log1p(d.total_price)

# --- Sanity checks ---
print("\nFeature engineering complete.")
print(
    d[
        SEG_KEYS
        + [
            "sale_month",
            "seg_prev_month_median",
            "seg_roll_3m_median",
            "seg_roll_6m_median",
            "seg_momentum_3m",
            "seg_slope_6m",
        ]
    ].head(3)
)

nan_by_month = (
    d.groupby("sale_month")["seg_prev_month_median"]
     .apply(lambda s: s.isna().mean())
)
print("\nNaN rate of seg_prev_month_median by month (first 6):")
print(nan_by_month.head(6))

# --- Persist ---
save_df(
    d,
    "04_feature_engineered_dataset",
    "features",
)


# In[10]:


# def add_static_features(frame: pd.DataFrame, min_date: pd.Timestamp) -> pd.DataFrame:
#     """Identity + composition features. Nothing here depends on the target,
#     so there is no leakage risk."""
#     out = frame.copy()

#     # Log of launch price — the model works in log(price) space, so log the
#     # input too. Kept because we saw a clear premium-tier composition shift.
#     out["log_launch_price"] = np.log1p(out["launch_price"])

#     # Age in months since release, as a continuous feature.
#     # Not 30 or 31 because months aren't equal length; 
#     # 30.44 is the long-run average, so it's unbiased across the whole dataset. 
#     # 365.2425 (not 365.25) because the Gregorian leap rules — every 4th year, 
#     # except every 100th, except every 400th — give 97 leap years per 400, not 100.
#     out["age_months"] = (out["sale_date"] - out["release_date"]).dt.days / 30.44

#     # Calendar-time index (integer months since the dataset begins).
#     # This feature is just "which month is it, counted from the beginning." 
#     # Monotonic, integer, no cyclical wrapping — the tree can use it as a trend axis.
#     out["ym_idx"] = (out.sale_date.dt.year - min_date.year) * 12 + \
#                     (out.sale_date.dt.month - min_date.month)

#     # Categorical interaction strings. These let CatBoost learn
#     # generation × grade, generation × storage, etc. without extra columns.
#     out["gen_grade"]          = out.generation.astype(str) + "_" + out.appearance.astype(str)
#     out["channel_grade"]      = out.customer_type.astype(str) + "_" + out.appearance.astype(str)
#     out["gen_storage"]        = out.generation.astype(str) + "_" + out.storage_gb.astype(str)
#     out["gen_customer"]       = out.generation.astype(str) + "_" + out.customer_type.astype(str)
#     out["storage_appearance"] = out.storage_gb.astype(str) + "_" + out.appearance.astype(str)

#     # Ensure categorical typing for the two new composition features so that
#     # CatBoost treats them as categoricals, not strings.
#     out["sale_country"] = out["sale_country"].astype("category")
#     out["color"]        = out["color"].astype("category")

#     return out


# def add_calendar_features(frame: pd.DataFrame, min_date: pd.Timestamp) -> pd.DataFrame:
#     """Cyclic calendar encodings. Whether these earn their keep is decided in
#     §5 — by default we disable them in the model feature set because `ym_idx`
#     already captures the trend, and adding month-sin/cos gave no measurable
#     improvement while adding extrapolation risk for out-of-window months."""
#     out = frame.copy()
#     out["year"]      = out.sale_date.dt.year # calendar year
#     out["month"]     = out.sale_date.dt.month # calendar month (1–12)
#     out["dow"]       = out.sale_date.dt.dayofweek # day of week (0=Mon, 6=Sun)
#     out["week"]      = out.sale_date.dt.isocalendar().week.astype(int) # week of year (1–53)
#     out["month_sin"] = np.sin(2 * np.pi * out.month / 12) # cyclical encoding of month (Jan=0, Dec≈0)
#     out["month_cos"] = np.cos(2 * np.pi * out.month / 12) # cyclical encoding of month (Jan=1, Dec≈-1)
#     out["dow_sin"]   = np.sin(2 * np.pi * out.dow   / 7) # cyclical encoding of day-of-week (Mon=0, Sun≈0)
#     out["dow_cos"]   = np.cos(2 * np.pi * out.dow   / 7) # cyclical encoding of day-of-week (Mon=1, Sun≈-1)
#     out["trend_idx"] = ((out.sale_date.dt.year - min_date.year) * 12
#                         + (out.sale_date.dt.month - min_date.month)) # monotonic integer trend index (months since dataset start)
#     return out


# # --- Segment recency features (horizon-aware) ------------------------------
# SEG_KEYS = ["generation", "storage_gb", "grade_ord", "customer_type"]

# def add_segment_dynamics(frame: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
#     """
#     Segment-level recency features, computed with an explicit forecast horizon.

#     For every row in calendar month M, every `seg_*` feature is built from data
#     up to month `M - horizon` — i.e. exactly the information that would be
#     available `horizon` months before that row's date. horizon=2 is the actual
#     deployment gap (August data → October forecast).
#     """
#     out = frame.copy()

#     # Monthly median per segment, then lag it by `horizon` and roll.
#     seg_month = (out.groupby(SEG_KEYS + ["sale_month"]).total_price
#                     .agg(["median", "count"]).reset_index()
#                     .sort_values(SEG_KEYS + ["sale_month"]))

#     g = seg_month.groupby(SEG_KEYS)["median"]
#     seg_month["seg_prev_month_median"] = g.shift(horizon)
#     seg_month["seg_roll_3m_median"]    = g.transform(
#         lambda s: s.shift(horizon).rolling(3, min_periods=1).median())
#     seg_month["seg_roll_6m_median"]    = g.transform(
#         lambda s: s.shift(horizon).rolling(6, min_periods=1).median())
#     # a ratio of levels. "Is the recent 3-month level above or below the 6-month level?"
#     seg_month["seg_momentum_3m"]       = (seg_month.seg_roll_3m_median
#                                            / seg_month.seg_roll_6m_median - 1)

#     # Short-term log-slope over the previous 6 months.
#     seg_month["log_med"] = np.log(seg_month["median"])
#     seg_month["log_med_diff"] = seg_month.groupby(SEG_KEYS)["log_med"].diff()
#     #  a rate. "How fast is this segment's price moving, per month, on average?"
#     seg_month["seg_slope_6m"] = (seg_month.groupby(SEG_KEYS)["log_med_diff"]
#                                   .transform(lambda s: s.shift(horizon)
#                                              .rolling(6, min_periods=3).mean()))

#     seg_cols = ["seg_prev_month_median", "seg_roll_3m_median",
#                 "seg_roll_6m_median", "seg_momentum_3m", "seg_slope_6m"]
#     out = (out.drop(columns=[c for c in seg_cols if c in out.columns], errors="ignore")
#               .merge(seg_month[SEG_KEYS + ["sale_month"] + seg_cols],
#                      on=SEG_KEYS + ["sale_month"], how="left"))

#     # Fallback for brand-new segments with no prior history: use the segment's
#     # overall median instead of leaving NaN (CatBoost handles NaN, but linear
#     # models cannot).
#     for c in ["seg_prev_month_median", "seg_roll_3m_median", "seg_roll_6m_median"]:
#         out[c] = out[c].fillna(out.groupby(SEG_KEYS)["total_price"].transform("median"))
#     out["seg_momentum_3m"] = out["seg_momentum_3m"].fillna(0)
#     out["seg_slope_6m"]    = out["seg_slope_6m"].fillna(0)
#     return out


# # --- Apply the feature engineering -----------------------------------------
# MIN_DATE = d.sale_date.min()
# d = add_static_features(d, MIN_DATE)
# d = add_calendar_features(d, MIN_DATE)
# d["log_price"] = np.log(d.total_price)

# print("Feature engineering complete.")
# d.head(3)

# save_df(d, "04_feature_engineered_dataset", "features")


# ## 5. Feature selection — decided once, reused everywhere
# 
# Everything engineered by `add_static_features` and `add_segment_dynamics` survives into both feature sets — 10 categorical/static plus 5 segment features, 15 engineered columns total. Everything engineered by `add_calendar_features` — year, month, dow, week, month_sin/cos, dow_sin/cos, trend_idx — is computed but dropped by `USE_CALENDAR_FEATURES = False`, because `ym_idx` already captures calendar time as a linear trend, and the extra six cyclic columns show no measurable benefit in the backtest while adding extrapolation risk for October — a month outside the window they were fit on.
# 
# Three real reasons behind that sentence:
# 
# 1. **Redundancy.** ym_idx is already a monotonic time axis. trend_idx is literally the same formula — it's a duplicate column. Adding it would give the tree two identical inputs and no new information.
#     
# 2. **No measured gain.** The backtest indicated month-sin/cos didn't improve MAE. If a feature doesn't move the metric, it's just noise the tree has to filter out.
# 
# 3. **Extrapolation risk.** Cyclic encodings assume the pattern repeats every year. October 2026 is outside the fitting window — if the seasonal pattern shifted, the model would confidently apply a stale cycle. A linear ym_idx trend extrapolates more conservatively.
# 
# 
# 

# In[11]:


# Whether to include the cyclic calendar features. Default: no.
# `ym_idx` already captures calendar time as a linear trend, and the extra
# six cyclic columns (week, month_sin/cos, dow_sin/cos) show no measurable
# benefit in the backtest while adding extrapolation risk for October —
# a month outside the window they were fit on.
USE_CALENDAR_FEATURES = False

# --- Tree-model feature set ------------------------------------------------
STATIC_FEATURES = [
    "age_months",           # device age, the single strongest price driver
    "log_launch_price",     # premium-tier composition signal
    "grade_ord",            # A/B/C ordinal
    "storage_gb",           # capacity
    "ym_idx",               # calendar time since dataset start
]

CATEGORICAL_FEATURES = [
    "generation", "customer_type",              # base identity
    "gen_grade", "channel_grade",               # interactions
    "gen_storage", "gen_customer",
    "storage_appearance",                       # storage × grade
    "sale_country",                             # composition feature
    "color",                                    # composition feature
]

SEGMENT_FEATURES = [
    "seg_prev_month_median", "seg_roll_3m_median", "seg_roll_6m_median",
    "seg_momentum_3m", "seg_slope_6m",
]

CALENDAR_FEATURES = ["trend_idx", "week", "month_sin", "month_cos",
                     "dow_sin", "dow_cos"]

FULL_FEATURES = (STATIC_FEATURES + CATEGORICAL_FEATURES + SEGMENT_FEATURES
                 + (CALENDAR_FEATURES if USE_CALENDAR_FEATURES else []))
FULL_CATS     = CATEGORICAL_FEATURES

# --- Linear-model feature set ----------------------------------------------
# The linear model keeps things interpretable: numeric features stay numeric,
# categoricals get encoded with a low-dimensional scheme (§7.2) rather than
# one-hot, so the input matrix stays small and stable.
LINEAR_FEATURES = [
    "age_months", "log_launch_price", "grade_ord", "storage_gb",
    "ym_idx", "generation", "customer_type",
] + SEGMENT_FEATURES
LINEAR_CATS = ["generation", "customer_type", "sale_country", "color",
               "gen_grade", "channel_grade", "gen_storage", "gen_customer",
               "storage_appearance"]

print("Tree / CatBoost feature set :", len(FULL_FEATURES), "features")
print("Linear / Ridge feature set  :", len(LINEAR_FEATURES), "numeric +"
      f" {len(LINEAR_CATS)} categorical (target-encoded)")


# ## 6. Exploratory analysis (Plotly)
# 
# All figures are interactive. Hover for exact values; zoom for detail.

# In[12]:


eda = d[d.generation.isin(TARGET_GENERATIONS)].copy()

# --- Distribution by generation / grade / channel --------------------------
fig = make_subplots(rows=1, cols=3,
                    subplot_titles=("Price by generation", "Price by grade", "Price by channel"))
for col, dim in enumerate(["generation", "appearance", "customer_type"], start=1):
    for v in sorted(eda[dim].astype(str).unique()):
        sub = eda[eda[dim].astype(str) == v]
        fig.add_trace(go.Box(y=sub.total_price, name=str(v), boxmean=True),
                      row=1, col=col)
fig.update_layout(height=420, showlegend=False,
                  title="Price distributions by generation / grade / channel")
fig.show()
save_fig(fig, "05c_recent_monthly_trend_by_gen_channel")
save_fig(fig, "05b_price_vs_age_by_generation")
save_fig(fig, "05a_price_distributions_by_gen_grade_channel")

# --- Age vs price, per generation ------------------------------------------
fig = go.Figure()
for gen in TARGET_GENERATIONS:
    sub = eda[eda.generation == gen].copy()
    sub["age_bucket"] = (sub.age_months // 1).astype(int)
    monthly = sub.groupby("age_bucket").total_price.median().reset_index()
    fig.add_trace(go.Scatter(x=monthly.age_bucket, y=monthly.total_price,
                              mode="lines+markers", name=f"Gen {gen}"))
fig.update_layout(title="Median price vs device age, per generation",
                  xaxis_title="Device age (months since release)",
                  yaxis_title="Median transaction price (EUR)",
                  height=500)
fig.show()

# --- Recent monthly trend by (generation, channel) -------------------------
fig = go.Figure()
for gen in TARGET_GENERATIONS:
    for ct in ["B2B", "B2C"]:
        sub = eda[(eda.generation == gen) & (eda.customer_type == ct)]
        monthly = sub.groupby("sale_month").total_price.median().reset_index()
        if monthly.empty:
            continue
        fig.add_trace(go.Scatter(x=monthly.sale_month, y=monthly.total_price,
                                  mode="lines+markers", name=f"Gen {gen} {ct}"))
fig.update_layout(title="Monthly median price, last 18 months, per generation/channel",
                  xaxis_title="Sale month", yaxis_title="Median price (EUR)",
                  height=500)
fig.show()


# ## 7. Modelling framework and model families
# 
# ### 7.1 The rolling backtest — how every model is evaluated
# 
# Every model is judged on **2-month-ahead** forecasts, not 1-month-ahead.
# The most recent real data is August; we are pricing October. Any evaluation
# that trains on month `M` and validates on month `M+1` is measuring an easier
# problem than the one we actually face at deployment.
# 
# For each origin month in the history:
#   1. Train on all rows with `sale_date <= origin`.
#   2. Predict the month `origin + 2`.
#   3. Score against the actual sales in that month.
# 
# We record both **training** and **validation** MAE at every origin, so
# `under-` and `over-fitting` are visible per config.

# In[13]:


def get_backtest_origins(frame: pd.DataFrame, horizon: int,
                          min_train_months: int = 6) -> list:
    """Monthly origins with enough history to train and enough future data to score."""
    min_date, max_date = frame.sale_date.min(), frame.sale_date.max()
    earliest = (min_date + pd.DateOffset(months=min_train_months)).to_period("M").to_timestamp("M")
    latest   = (max_date - pd.DateOffset(months=horizon)).to_period("M").to_timestamp("M")
    if latest < earliest:
        return []
    return list(pd.date_range(earliest, latest, freq="ME"))


def metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict:
    """Metrics in EUR space (back-transformed from log)."""
    y_true, y_pred = np.expm1(y_true_log), np.expm1(y_pred_log)
    err = y_pred - y_true
    return {
        "MAE_eur":  float(mean_absolute_error(y_true, y_pred)),
        "RMSE_eur": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE_pct": float(np.mean(np.abs(err) / y_true) * 100),
        "bias_pct": float(np.mean(err / y_true) * 100),   # signed: + = over-predicting
        "n":        int(len(y_true)),
    }


def run_backtest(fit_predict_fn, population: pd.DataFrame, features, cats, horizon,
                  min_train_months: int = 6, min_val_rows: int = 5,
                  return_predictions: bool = False):
    """
    Rolling backtest harness. Every model family plugs in here via the same
    `fit_predict_fn(train_df, val_df, features, cats) -> (train_pred_log, val_pred_log)`
    interface, so the whole benchmark grid is apples-to-apples.
    """
    horizon_df = add_segment_dynamics(population, horizon=horizon)
    origins = get_backtest_origins(horizon_df, horizon, min_train_months)

    rows, pred_rows = [], []
    id_cols = ["generation", "storage_gb", "customer_type", "appearance",
               "sale_date", "total_price"]
    for origin in origins:
        target_month = (origin + pd.DateOffset(months=horizon)).to_period("M").to_timestamp()
        train_df = horizon_df[horizon_df.sale_date <= origin].dropna(subset=features + ["log_price"])
        val_df   = horizon_df[horizon_df.sale_month == target_month].dropna(subset=features + ["log_price"])
        if len(train_df) < 30 or len(val_df) < min_val_rows:
            continue

        train_pred_log, val_pred_log = fit_predict_fn(train_df, val_df, features, cats)

        m_train = metrics(train_df.log_price.values, train_pred_log)
        m_val   = metrics(val_df.log_price.values,   val_pred_log)
        rows.append({
            "origin": origin, "target_month": target_month,
            "train_MAE_eur": m_train["MAE_eur"], "val_MAE_eur": m_val["MAE_eur"],
            "val_MAPE_pct":  m_val["MAPE_pct"],   "val_bias_pct": m_val["bias_pct"],
            "n_train": m_train["n"], "n_val": m_val["n"],
            # Overfit gap: how much worse validation is than training, as a
            # fraction of training error. Near 0 = fits generalise; large
            # positive = memorising train, not learning transferable signal.
            "overfit_gap_pct": (m_val["MAE_eur"] - m_train["MAE_eur"])
                                / max(m_train["MAE_eur"], 1e-6) * 100,
        })
        if return_predictions:
            block = val_df[id_cols].copy()
            block["origin"] = origin
            block["pred_price"] = np.expm1(val_pred_log)
            pred_rows.append(block)

    bt_df = pd.DataFrame(rows)
    if return_predictions:
        pred_df = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame(columns=id_cols)
        return bt_df, pred_df
    return bt_df


def summarise_backtest(bt: pd.DataFrame) -> dict:
    if bt.empty:
        return {"mean_val_MAE_eur": np.nan, "mean_val_MAPE_pct": np.nan,
                "mean_bias_pct": np.nan, "mean_overfit_gap_pct": np.nan,
                "n_origins": 0}
    return {
        "mean_val_MAE_eur":     bt.val_MAE_eur.mean(),
        "std_val_MAE_eur":      bt.val_MAE_eur.std(),
        "mean_val_MAPE_pct":    bt.val_MAPE_pct.mean(),
        "mean_bias_pct":        bt.val_bias_pct.mean(),
        "mean_overfit_gap_pct": bt.overfit_gap_pct.mean(),
        "n_origins":            len(bt),
    }

print("Backtest harness ready.")


# ### 7.2 Low-dimensional encoding for the linear model
# 
# `One-hot` encoding would add ~120 sparse columns for our categoricals. Instead
# we use **smoothed target encoding** (with `out-of-fold` computation on the
# training set to prevent leakage). Each categorical becomes a single float
# column, keeping the Ridge input matrix small and the model stable.
# 
# This is the code that lets us say "Ridge is genuinely competitive" — with
# one-hot, Ridge cannot regularise effectively on this many categoricals.

# In[14]:


class SmoothedTargetEncoder:
    """
    Collapses each categorical to a single float column via smoothed target
    encoding:

        encoded = (sum_y + prior × smoothing) / (count + smoothing)

    where `prior` is the global mean of the target and `smoothing` is the
    shrinkage strength. Rare categories are pulled toward the prior; common
    categories keep their mean.

    Out-of-fold (OOF) computation on the training set is essential:
    without it, the encoded column is just a memorised target mean and Ridge
    will overfit. We split train into k folds, encode each fold using the other
    folds' data, and store the full-train maps for later use on val/test.
    """

    def __init__(self, cats, target_col="log_price",
                 smoothing=20.0, n_folds=5, seed=42, add_frequency=False):
        self.cats = list(cats)
        self.target_col = target_col
        self.smoothing = float(smoothing)
        self.n_folds = int(n_folds)
        self.seed = int(seed)
        self.add_frequency = bool(add_frequency)
        self.prior_ = None
        self.maps_ = {}         # cat_name → pd.Series(index=category, value=encoded)
        self.freq_maps_ = {}    # cat_name → pd.Series(index=category, value=frequency)

    def _fit_one(self, series, y):
        s = series.astype(str)
        df = pd.DataFrame({"cat": s.values, "y": np.asarray(y, dtype=float)})
        agg = df.groupby("cat")["y"].agg(["sum", "count"])
        smoothed = (agg["sum"] + self.prior_ * self.smoothing) / (agg["count"] + self.smoothing)
        freq = df.groupby("cat").size() / len(df)
        return smoothed, freq

    def fit(self, train_df):
        """Fit full maps on the entire training set (used for transform on val)."""
        y = train_df[self.target_col].values
        self.prior_ = float(np.mean(y))
        for c in self.cats:
            m, f = self._fit_one(train_df[c], y)
            self.maps_[c] = m
            self.freq_maps_[c] = f
        return self

    def transform(self, df):
        """Apply stored maps. Unseen categories fall back to the prior."""
        out = pd.DataFrame(index=df.index)
        for c in self.cats:
            key = df[c].astype(str)
            out[f"{c}__te"] = key.map(self.maps_[c]).fillna(self.prior_).astype(float).values
            if self.add_frequency:
                out[f"{c}__freq"] = key.map(self.freq_maps_[c]).fillna(0.0).astype(float).values
        return out

    def fit_transform_oof(self, train_df):
        """OOF encoding for the training set — avoids leakage."""
        y = train_df[self.target_col].values
        self.prior_ = float(np.mean(y))

        # Full maps, stored for later transform().
        for c in self.cats:
            m, f = self._fit_one(train_df[c], y)
            self.maps_[c] = m
            self.freq_maps_[c] = f

        out = pd.DataFrame(index=train_df.index)
        for c in self.cats:
            out[f"{c}__te"] = np.empty(len(train_df), dtype=float)
            if self.add_frequency:
                out[f"{c}__freq"] = np.empty(len(train_df), dtype=float)

        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
        for tr_idx, va_idx in kf.split(train_df):
            tr_df, va_df = train_df.iloc[tr_idx], train_df.iloc[va_idx]
            y_tr = tr_df[self.target_col].values
            prior_tr = float(np.mean(y_tr))

            for c in self.cats:
                s = tr_df[c].astype(str)
                tmp = pd.DataFrame({"cat": s.values, "y": y_tr})
                agg = tmp.groupby("cat")["y"].agg(["sum", "count"])
                smoothed = (agg["sum"] + prior_tr * self.smoothing) / (agg["count"] + self.smoothing)

                key = va_df[c].astype(str)
                out.loc[va_df.index, f"{c}__te"] = key.map(smoothed).fillna(prior_tr).values

                if self.add_frequency:
                    freq = tmp.groupby("cat").size() / len(tmp)
                    out.loc[va_df.index, f"{c}__freq"] = key.map(freq).fillna(0.0).values

        return out


def encode_linear(train_df, val_df, features, cats,
                  encoder_type="target", smoothing=20.0, n_folds=5):
    """
    Return (X_train, X_val) with categoricals collapsed to a single float
    column each. Numeric features pass through unchanged.
    """
    num_cols = [f for f in features if f not in cats]

    Xtr_num = train_df[num_cols].astype(float).reset_index(drop=True)
    Xva_num = val_df[num_cols].astype(float).reset_index(drop=True)

    if encoder_type == "target":
        enc = SmoothedTargetEncoder(cats, smoothing=smoothing, n_folds=n_folds)
        Xtr_cat = enc.fit_transform_oof(train_df).reset_index(drop=True)
        Xva_cat = enc.transform(val_df).reset_index(drop=True)
    elif encoder_type == "frequency":
        # Frequency-only encoding: 1 column per categorical, zero leakage risk.
        Xtr_cat = pd.DataFrame(index=train_df.index)
        Xva_cat = pd.DataFrame(index=val_df.index)
        for c in cats:
            freq = train_df[c].astype(str).value_counts(normalize=True)
            Xtr_cat[f"{c}__freq"] = train_df[c].astype(str).map(freq).fillna(0.0).values
            Xva_cat[f"{c}__freq"] = val_df[c].astype(str).map(freq).fillna(0.0).values
        Xtr_cat = Xtr_cat.reset_index(drop=True)
        Xva_cat = Xva_cat.reset_index(drop=True)
    else:
        raise ValueError(f"Unknown encoder_type: {encoder_type}")

    return pd.concat([Xtr_num, Xtr_cat], axis=1), pd.concat([Xva_num, Xva_cat], axis=1)


print("Target encoder ready.")


# ## 7.3 The model families
# 
# We deliberately selected a small set of complementary model families rather than
# an exhaustive list of forecasting algorithms. Together they span the
# **accuracy–simplicity spectrum** and cover the two main failure modes we care
# about:
# 
# - **Overfitting on thin segments** — flexible models can mistake noise for signal.
# - **Underfitting on rich segments** — simple models can miss genuine non-linear
#   interactions.
# 
# The goal is therefore not to test every possible algorithm, but to cover the
# important modelling regimes while keeping the final grid computationally
# manageable, interpretable, and easy to diagnose.
# 
# ### 7.3.1 The four model families
# 
# | Family | Learns parameters? | Used in the final grid? | Main role |
# |---|---|---|---|
# | **NaiveDecay** | No — `rule-based trend extrapolation` | Yes (baseline) | Establishes a trend-based floor |
# | **RecentMedian** | No — `segment's recent median` | Yes (baseline) | Establishes the simplest floor |
# | **RollingTrendRegression (Ridge, tuned)** | Yes — `regularised linear` | Yes | Stable model for thin B2C cells |
# | **CatBoost (Tuned / MonotonicAge)** | Yes — `gradient-boosted trees` | Yes | Flexible model for rich populations; two variants provide flexibility and stability |
# 
# We dropped **RollingTrendRegression Untuned (OLS)** from the grid. In the full
# experiment it showed a **500%+ overfit gap** and never won a single cell, so
# carrying it adds compute without adding useful signal.
# 
# ---
# 
# ### 7.3.2 NaiveDecay — the "no model" baseline
# 
# **What it is:** A rule-based forecast with no learned parameters.
# 
# It takes the segment's recent 3-month median price and projects it forward using
# the segment's recent 6-month log-price slope:
# 
#     forecast = recent_3m_median × exp(log_slope × horizon)
# 
# **Why we included it:**
# 
# - Provides a simple accuracy floor.
# - Uses horizon-aligned features, avoiding train/serve mismatch.
# - Represents a simple trend-based approach that can be used without ML.
# 
# It is useful when depreciation is smooth and recent trends are reliable, but can
# be sensitive to noisy recent slopes.
# 
# ---
# 
# ### 7.3.3 RecentMedian — the simplest baseline
# 
# **What it is:** The segment's recent 3-month median with **no trend adjustment**:
# 
#     forecast = recent_3m_median
# 
# **Why we included it:**
# 
# - Provides an even simpler benchmark than NaiveDecay.
# - Is highly robust to outliers.
# - Provides a useful reference point for detecting unusually aggressive model
#   predictions.
# 
# It is particularly useful for very thin segments, but cannot capture genuine
# price trends.
# 
# ---
# 
# ### 7.3.4 RollingTrendRegression (Ridge) — the simple model
# 
# **What it is:** A regularised linear model predicting `log(price)`.
# 
# It combines device characteristics, calendar information, and segment-recency
# features. Categorical variables use smoothed target encoding, and the Ridge
# regularisation strength is tuned using the rolling backtest.
# 
# **Why we included it:**
# 
# - Simple and easy to explain.
# - Regularisation makes it more stable on smaller populations.
# - Captures the main `additive effects` without the flexibility of a tree model.
# - Provides an important hedge against CatBoost overfitting.
# 
# It performs particularly well on thinner B2C cells, but cannot capture complex
# feature interactions as effectively as tree-based models.
# 
# **Why not OLS?** Untuned OLS showed a **500%+ overfit gap** in the full
# experiment and never won a cell. Ridge provides the regularisation needed to
# make the linear approach viable.
# 
# ---
# 
# ### 7.3.5 CatBoost — the flexible model
# 
# **What it is:** Gradient-boosted decision trees trained on `log(price)`, with
# native categorical handling.
# 
# CatBoost can capture non-linear relationships and interactions such as
# `age × generation` or `storage × grade` that a linear model cannot represent.
# 
# We carry two variants:
# 
# | Variant | Constraint | Role |
# |---|---|---|
# | **CatBoost (Tuned)** | None | Maximum modelling flexibility |
# | **CatBoost (TunedMonotonicAge)** | Price cannot increase with age | Greater stability on thin segments |
# 
# The two variants use the same underlying gradient-boosted tree machinery. The
# difference is the monotonic constraint applied to `age_months`.
# 
# ---
# 
# ## 7.3.6 Why CatBoost is two candidates, not one
# 
# **CatBoost (Tuned)** and **CatBoost (TunedMonotonicAge)** share the same
# gradient-boosted decision-tree machinery. The difference is a constraint on
# `age_months`.
# 
# ### Normal CatBoost (CatBoost (Tuned))
# 
# At each split, the algorithm selects the feature and threshold that most reduce
# the loss (MAE in log(price) space). It is free to learn non-linear relationships
# between features and price.
# 
# On thin segments, this flexibility can produce a wiggly age–price curve. If the
# training window contains a temporary spike — for example, a one-off event that
# makes 30-month-old devices look more expensive than 29-month-old devices —
# normal CatBoost can learn that spike.
# 
# The model may therefore fit the training window extremely well while
# generalising poorly.
# 
# ### Monotone CatBoost (CatBoost (TunedMonotonicAge))
# 
# The model is identical except that we pass a `monotone_constraints` array
# telling CatBoost which features must move price in a fixed direction:
# 
#     monotone_constraints = [-1 if f == "age_months" else 0 for f in features]
# 
# - `-1` on `age_months` means the model's output must be **non-increasing** in
#   `age_months`: an older device can never be predicted more expensive than a
#   younger one, holding all other features fixed.
# - `0` on every other feature means no constraint; those features are learned
#   freely.
# 
# CatBoost enforces this internally by rejecting splits that would create a
# `monotonicity violation`. The result is an age–price curve that is guaranteed
# to slope downward.
# 
# ### Illustrative mechanism
# 
# *The following is illustrative, not actual notebook output.*
# 
# | Device age | Normal CatBoost | Monotone CatBoost |
# |---:|---:|---:|
# | 24 months | €560 | €560 |
# | 25 months | €585 ← "wiggle up" from a training spike | €555 |
# | 26 months | €570 | €550 |
# 
# Normal CatBoost learned a temporary spike in the training window and
# extrapolated it forward.
# 
# Monotone CatBoost mathematically cannot do this — it must stay at or below
# €560 as age increases.
# 
# ### Why keep both?
# 
# The monotone constraint incorporates a piece of domain knowledge we already
# have: **devices depreciate**.
# 
# It:
# 
# - **Prevents overfitting to noise.** A wiggly curve that fits temporary spikes
#   is more likely to be memorising than learning. The constraint removes that
#   degree of freedom.
# - **Reduces prediction variance.** On thin segments, the unconstrained tree can
#   react strongly to small changes in the training data. The monotone version
#   is more stable.
# - **Preserves most of the useful flexibility** when the underlying
#   age–price relationship is genuinely monotone.
# 
# The trade-off is real: the monotone model cannot represent genuinely
# non-monotone age effects. Whether that trade-off is worthwhile in MAE terms is
# determined by the out-of-sample backtest and routing results, rather than being
# assumed in advance.
# 
# 
# Accordingly both answer different questions:
# - **Normal CatBoost asks:** `what curve fits the data best?`
# - **Monotone CatBoost asks:** `what curve fits the data best, given that it is
#  not allowed to go up as age increases?`
# 
# 
# For a depreciating asset such as a used device, the second formulation is
# particularly useful on segments with limited history, where an unconstrained
# model has more opportunity to interpret noise as signal.
# 
# ---
# 
# ## 7.3.7 How the families fit together
# 
# The families are not intended to compete for one universal winner. They form a
# **portfolio of complementary approaches**:
# 
# | Family | Main role |
# |---|---|
# | **NaiveDecay** | Trend-based accuracy floor |
# | **RecentMedian** | Robust simplicity baseline |
# | **Ridge** | Stable model for thin segments |
# | **CatBoost (Tuned)** | High-capacity model for rich segments |
# | **CatBoost (MonotonicAge)** | High-capacity model with additional stability |
# 
# The **routing rule** then selects the appropriate family per cell based on
# `out-of-sample rolling-backtest evidence`.
# 
# The key principle is simple:
# 
# > **Use flexible models where the data supports them, and simpler models where
# > flexibility creates more risk than value.**
# ```
# 

# In[15]:


# --- Baseline 1: NaiveDecay -------------------------------------------------
def naive_decay_fit_predict(train_df, val_df, features, cats, model_sink=None):
    """
    Rule-based: project the segment's own recent median forward by its recent
    log-slope over the forecast horizon. No fitted parameters -- immune to the
    horizon-mismatch problem by construction, and nothing to persist.
    `model_sink` is accepted for interface compatibility with the fitted
    families below; it is left untouched here since there is no model object.
    """
    def _predict(frame):
        base = np.log(frame["seg_roll_3m_median"].clip(lower=1.0))
        return (base + frame["seg_slope_6m"].fillna(0) * FORECAST_HORIZON_MONTHS).values
    return _predict(train_df), _predict(val_df)


# --- Baseline 2: RecentMedian ----------------------------------------------
def recent_median_fit_predict(train_df, val_df, features, cats, model_sink=None):
    """Rule-based: the segment's recent 3-month median, no trend adjustment.
    Also nothing to persist -- `model_sink` is accepted but unused."""
    def _predict(frame):
        return np.log(frame["seg_roll_3m_median"].clip(lower=1.0)).values
    return _predict(train_df), _predict(val_df)


# --- Rolling Trend Regression (Ridge) --------------------------------------
def make_ridge_fit_predict(alpha: float | None = None,
                            encoder_type: str = "target",
                            smoothing: float = 20.0):
    """
    Linear model on log(price), refit from scratch at every origin. When
    `alpha` is None it is plain OLS; otherwise Ridge with that alpha.

    Categoricals are target-encoded (Section 7.2) so the input stays
    low-dimensional. Pass `model_sink={}` to capture the fitted sklearn
    estimator (and the encoder settings used to build its inputs) for later
    persistence -- used by the production forecast step (Section 11) to save
    every model it actually deploys.
    """
    def fit_predict(train_df, val_df, features, cats, model_sink=None):
        Xtr, Xva = encode_linear(train_df, val_df, features, cats,
                                  encoder_type=encoder_type, smoothing=smoothing)
        model = (LinearRegression() if alpha is None
                 else Ridge(alpha=alpha, random_state=RANDOM_STATE))
        model.fit(Xtr.values, train_df["log_price"].values)
        if model_sink is not None:
            model_sink["model"] = model
            model_sink["family"] = "RollingTrendRegression"
            model_sink["alpha"] = alpha
            model_sink["encoder_type"] = encoder_type
            model_sink["smoothing"] = smoothing
            model_sink["feature_columns"] = list(Xtr.columns)
        return model.predict(Xtr.values), model.predict(Xva.values)
    return fit_predict


# --- CatBoost ---------------------------------------------------------------
from catboost import CatBoostRegressor

def make_catboost_fit_predict(params: dict):
    """
    Gradient-boosted trees on log(price), refit at every origin.
    CatBoost handles categoricals natively via `cat_features`, so we pass them
    through unencoded and let CatBoost apply its own ordered target statistics.

    Pass `model_sink={}` to capture the fitted CatBoostRegressor for later
    persistence (see `make_ridge_fit_predict` above for the same pattern).
    """
    def fit_predict(train_df, val_df, features, cats, model_sink=None):
        model = CatBoostRegressor(**params, random_seed=RANDOM_STATE,
                                   verbose=0, allow_writing_files=False)
        model.fit(train_df[features], train_df["log_price"],
                  cat_features=cats, verbose=0)
        if model_sink is not None:
            model_sink["model"] = model
            model_sink["family"] = "CatBoost"
            model_sink["params"] = params
            model_sink["feature_columns"] = list(features)
            model_sink["cat_features"] = list(cats)
        return model.predict(train_df[features]), model.predict(val_df[features])
    return fit_predict


def make_catboost_monotone_fit_predict(params: dict, features: list,
                                        monotone_feature: str = "age_months",
                                        direction: int = -1):
    """
    Same as CatBoost, but with a *monotone constraint* forcing the model never
    to predict a higher price for an older device (all else equal).

    Why this matters: unconstrained trees are free to fit a non-monotone age
    curve on thin segments, which is precisely the "wiggle" the business team
    flagged. The constraint encodes what we already know physically (depreciation)
    and typically halves the overfit gap on segments with limited history.
    Normal CatBoost asks: "what curve fits the data best?"
    Monotone CatBoost asks: "what curve fits the data best, given that it is not allowed to go up as age increases?"

    Pass `model_sink={}` to capture the fitted CatBoostRegressor (including the
    monotone_constraints vector actually applied) for later persistence.
    """
    mc = [direction if f == monotone_feature else 0 for f in features]
    def fit_predict(train_df, val_df, feats, cats, model_sink=None):
        model = CatBoostRegressor(**params, monotone_constraints=mc,
                                   random_seed=RANDOM_STATE,
                                   verbose=0, allow_writing_files=False)
        model.fit(train_df[feats], train_df["log_price"],
                  cat_features=cats, verbose=0)
        if model_sink is not None:
            model_sink["model"] = model
            model_sink["family"] = "CatBoost_MonotonicAge"
            model_sink["params"] = params
            model_sink["monotone_constraints"] = mc
            model_sink["feature_columns"] = list(feats)
            model_sink["cat_features"] = list(cats)
        return model.predict(train_df[feats]), model.predict(val_df[feats])
    return fit_predict

print("Model families defined (each fitted family now supports model_sink for persistence).")


# ### 7.4 Hyperparameter tuning with Optuna + Hyperband
# 
# The model hyperparameters are tuned with **Optuna**, with **Hyperband pruning**
# used to stop unpromising trials early. The objective is the **validation MAE
# from the rolling backtest** — never training MAE, which would reward
# memorisation rather than generalisation.
# 
# The purpose is not to exhaustively optimise every model, but to find a sensible configuration
# that generalises across time. The routing decision remains more
# important than squeezing out the last fraction of MAE from any individual
# model.
# 
# #### Ridge hyperparameter
# 
# **`alpha` — regularisation strength**
# 
# `alpha` controls how strongly Ridge penalises large model coefficients.
# 
# - **Low `alpha`** → the model behaves more like ordinary linear regression and
#   can fit the training data more closely, but is more vulnerable to noise and
#   multicollinearity.
# - **High `alpha`** → coefficients are shrunk more aggressively, producing a
#   simpler and more stable model, but potentially underfitting the data.
# - **Why tune it:** The appropriate amount of regularisation depends on the
#   amount of data, feature structure, and noise in each modelling problem.
#   Because our goal is out-of-sample forecasting, `alpha` is selected using
#   rolling validation rather than training fit.
# 
# In other words, `alpha` controls the main **bias–variance trade-off** for the
# Ridge model.
# 
# #### CatBoost hyperparameters
# 
# CatBoost has several parameters that control the complexity, learning speed,
# and regularisation of the boosted-tree ensemble.
# 
# **`depth` — tree complexity**
# 
# `depth` controls how many levels each decision tree can have.
# 
# - **Lower depth** → simpler trees that capture broad patterns and interactions.
# - **Higher depth** → more complex trees that can capture increasingly detailed
#   interactions between features.
# - **Why tune it:** Very shallow trees may underfit rich populations, while deep
#   trees can learn noise, particularly on thin segments.
# 
# `depth` therefore controls how much interaction complexity the model is
# allowed to learn.
# 
# **`learning_rate` — size of each boosting step**
# 
# `learning_rate` determines how much each new tree contributes to the final
# prediction.
# 
# - **Higher learning rate** → each tree makes a larger correction, so the model
#   learns faster but can become less stable.
# - **Lower learning rate** → each tree makes a smaller correction, generally
#   requiring more trees but allowing a more gradual fit.
# - **Why tune it:** The appropriate learning rate depends on the number and
#   complexity of the trees. A value that is too high can overfit quickly,
#   while one that is too low can leave the model underfit within the available
#   number of iterations.
# 
# **`l2_leaf_reg` — tree-level regularisation**
# 
# `l2_leaf_reg` controls the L2 regularisation applied to the leaf values of the
# trees.
# 
# - **Lower values** → less regularisation and more freedom to fit the training
#   data.
# - **Higher values** → stronger shrinkage of leaf values and therefore more
#   conservative predictions.
# - **Why tune it:** It provides another mechanism for controlling overfitting,
#   which is particularly relevant for the thinner segments where flexible
#   models can react strongly to noise.
# 
# **`iterations` — number of boosting rounds**
# 
# `iterations` controls how many trees are added to the ensemble.
# 
# - **Fewer iterations** → a smaller, faster model that may underfit.
# - **More iterations** → greater modelling capacity, particularly when combined
#   with a lower `learning_rate`.
# - **Why tune it:** The model needs enough boosting rounds to capture the signal,
#   but unnecessary rounds can eventually fit noise.
# 
# The interaction between `learning_rate` and `iterations` is important: a smaller
# learning rate generally requires more iterations to reach a similar level of
# fit. They are therefore tuned together rather than treated as completely
# independent choices.
# 
# #### Why use validation MAE rather than training MAE?
# 
# Training MAE measures how well the model explains observations it has already
# seen. A sufficiently flexible model can achieve a very low training error by
# learning noise and idiosyncrasies of the training window.
# 
# Our actual objective is different: **predict the next period from information
# available at the forecast date**.
# 
# The rolling backtest reproduces this situation by `training on an earlier window` and `evaluating on a later period`. Optuna therefore minimises:
# 
#     validation_MAE = mean(|actual_price - predicted_price|)
# 
# This makes the hyperparameter search directly aligned with the metric used to
# evaluate the final forecasting system.
# 
# #### Why Hyperband pruning?
# 
# Not every hyperparameter configuration deserves the full computational
# budget. **Hyperband** allows Optuna to stop poorly performing trials early and
# allocate more resources to promising configurations.
# 
# This is particularly useful for CatBoost because a trial with an unsuitable
# combination of `depth`, `learning_rate`, and `l2_leaf_reg` can be identified as
# uncompetitive before all boosting iterations are completed.
# 
# The combination of Optuna and Hyperband therefore gives us:
# 
# - **Optuna** → searches for promising hyperparameter combinations.
# - **Hyperband** → removes poor trials early.
# - **Rolling validation MAE** → ensures the search targets generalisation rather
#   than memorisation.
# - **Modest trial budget (`N_TUNING_TRIALS = 20`)** → keeps tuning
#   computationally practical.
# 
# The objective is consequently **reasonable, robust hyperparameters rather than
# the theoretically optimal configuration**. The final model choice is still
# determined by the out-of-sample performance and routing logic in §9, not by
# the tuning process alone.

# In[16]:


import optuna
from optuna.pruners import HyperbandPruner
optuna.logging.set_verbosity(optuna.logging.WARNING)

N_TUNING_TRIALS = 40


def tune_with_optuna(population, features, cats, horizon,
                      build_fit_predict_fn, suggest_params_fn,
                      n_trials=N_TUNING_TRIALS, min_train_months=6,
                      study_name="tuning"):
    """Generic Optuna+Hyperband tuner over the rolling backtest."""
    horizon_df = add_segment_dynamics(population, horizon=horizon)
    origins = get_backtest_origins(horizon_df, horizon, min_train_months)
    if not origins:
        return {}, None, pd.DataFrame()

    def objective(trial):
        params = suggest_params_fn(trial)
        fit_predict_fn = build_fit_predict_fn(params)
        running = []
        for i, origin in enumerate(origins):
            target_month = (origin + pd.DateOffset(months=horizon)).to_period("M").to_timestamp()
            train_df = horizon_df[horizon_df.sale_date <= origin].dropna(subset=features + ["log_price"])
            val_df   = horizon_df[horizon_df.sale_month == target_month].dropna(subset=features + ["log_price"])
            if len(train_df) < 30 or len(val_df) < 5:
                continue
            _, val_pred = fit_predict_fn(train_df, val_df, features, cats)
            running.append(metrics(val_df.log_price.values, val_pred)["MAE_eur"])
            trial.report(float(np.mean(running)), step=i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if not running:
            raise optuna.TrialPruned()
        return float(np.mean(running))

    study = optuna.create_study(direction="minimize", pruner=HyperbandPruner(),
                                 sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
                                 study_name=study_name)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_bt = run_backtest(build_fit_predict_fn(best_params), population,
                            features, cats, horizon, min_train_months)
    return best_params, study, best_bt


def suggest_ridge_params(trial):
    return {"alpha": trial.suggest_float("alpha", 1e-3, 100.0, log=True)}

def build_ridge_fit_predict(params):
    return make_ridge_fit_predict(alpha=params["alpha"])


def suggest_catboost_params(trial):
    return dict(
        iterations    = trial.suggest_int("iterations", 100, 600, step=50),
        learning_rate = trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        depth         = trial.suggest_int("depth", 3, 8),
        l2_leaf_reg   = trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
    )

def build_catboost_fit_predict(params):
    return make_catboost_fit_predict(params)

print("Tuning wrappers ready.")


# ## 8. Benchmark grid — training every candidate on every population
# 
# Each row in the resulting `leaderboard` is one **(training population × model family × tuning variant)** combination, scored on the same rolling backtest. The leaderboard is the raw evidence used by the routing step in §9.
# 
# ### What counts as a population?
# 
# In the code, `POPULATIONS` is built as:
# 
#     POPULATIONS[(gen_name, cust_name)] = build_population(gen_spec, cust_list)
# 
# A **population** is one `(generation-set, customer-set)` pair. It is not a single generation or a single customer type.
# 
# Each population is the intersection of:
# 
# - a **generation set** from `GENERATION_SETS` — this fixes `gens` and optionally `grades` (`grades=None` means all grades);
# - a **customer set** from `CUSTOMER_SETS` — this is a list of `customer_type` values passed to `d.customer_type.isin(cust_list)`.
# 
# If `GENERATION_SETS` has **5** entries and `CUSTOMER_SETS` has **3** entries, then `POPULATIONS` contains:
# 
# **5 × 3 = 15 populations**
# 
# Each population is a filtered DataFrame. Populations with fewer than **200 rows** are skipped.
# 
# ---
# 
# ### What are the customer types?
# 
# Customer types are the values contained in `CUSTOMER_SETS`. For example, the
# notebook uses types such as `B2B` and `B2C`. A customer set may contain a
# single type or a combination of types.
# 
# The exact three customer sets are defined by the keys of `CUSTOMER_SETS`:
# 
#     CUSTOMER_SETS.keys()
# 
# So:
# 
# - **Customer type** = a value in `d.customer_type`, e.g. `B2B` or `B2C`.
# - **Customer set** = a named list containing one or more customer types.
# 
# This distinction matters because the benchmark is performed at the
# **population level**: a population represents a specific generation scope
# combined with a specific customer scope.
# 
# ---
# 
# ### What are the model families?
# 
# The four families from §7.3 are represented in the benchmark as follows:
# 
# | Family | Tuning variants in this cell |
# |---|---|
# | **NaiveDecay** | `NA` — rule-based baseline |
# | **RecentMedian** | `NA` — rule-based baseline |
# | **RollingTrendRegression (Ridge)** | `Tuned` only |
# | **CatBoost** | `Untuned`, `Tuned`, `TunedMonotonicAge` |
# 
# CatBoost is one model family with up to three configurations. Ridge is one
# model family with one tuned configuration. The two rule-based baselines do not
# require tuning.
# 
# In the `leaderboard` DataFrame:
# 
# - `family` contains `NaiveDecay`, `RecentMedian`, `RollingTrendRegression`, or
#   `CatBoost`;
# - `tuned` distinguishes `NA`, `Untuned`, `Tuned`, and
#   `TunedMonotonicAge`.
# 
# ---
# 
# ### How many configurations?
# 
# For each population, the benchmark attempts to build:
# 
# - **3 always-on configurations:** `NaiveDecay`, `RecentMedian`, `CatBoost Untuned`
# - **+1** if Ridge tuning succeeds: `RollingTrendRegression Tuned`
# - **+2** if CatBoost tuning succeeds: `CatBoost Tuned` and
#   `CatBoost TunedMonotonicAge`
# 
# **Therefore, the theoretical maximum is:**
# 
# `6 model configurations per population`
# 
# With `15 populations`, the theoretical maximum number of leaderboard rows is:
# 
# `15 populations × 6 configurations = 90 leaderboard rows`
# 
# The `leaderboard` therefore represents the **actual scored set of valid
# experiments**, rather than the theoretical maximum.
# 
# ---
# 
# ### Why benchmark every candidate on every population?
# 
# The purpose of the benchmark grid is to avoid deciding in advance which model
# should be used for which population.
# 
# Every valid candidate is evaluated using the same rolling-backtest framework.
# This gives us an apples-to-apples comparison of model performance across
# different population sizes, generations, and customer groups.
# 
# This is important because a model that performs well on a large pooled
# population may not perform equally well on a thin B2C segment. Conversely, a
# simpler model may be competitive on a thin population even if a more flexible
# model performs better when much more data is available.
# 
# `The benchmark therefore produces the evidence needed for the routing rule rather than assuming the answer beforehand.`
# 
# ---
# 
# ### Compute note
# 
# ⚠ **Compute note.** This benchmark is intentionally computationally
# substantial because it evaluates several model configurations across multiple
# populations.
# 
# Roughly:
# 
# - **15 populations** = 5 generation sets × 3 customer sets
# - **Up to 6 configurations per population** = 4 families, with CatBoost
#   expanded to up to 3 variants
# - **Up to 20 tuning trials** for each tunable family (Ridge and CatBoost) per
#   population
# - **~15 rolling-backtest origins** per final configuration
# 
# This is the cost of performing the comparison consistently rather than
# selecting a model based on a single split or training error.
# 
# For a smoke test or development run, `N_TUNING_TRIALS` can be reduced. The
# final benchmark should use the intended tuning budget so that the leaderboard
# and routing decision are based on the same experimental setup.

# In[17]:


def build_population(gen_spec: dict, cust_list: list) -> pd.DataFrame:
    """
    Build a training population DataFrame from a (gens, grades) spec and a
    customer-type list. `grades=None` means "all grades".
    """
    gens   = gen_spec["gens"]
    grades = gen_spec["grades"]
    mask = d.generation.isin(gens) & d.customer_type.isin(cust_list)
    if grades is not None:
        mask &= d.appearance.astype(str).isin(grades)
    return d[mask].copy()


# --- Family parameters, aligned to the family spec --------------------------
# Every value below is a literal from the spec. No Optuna; no per-population
# tuning. The same params are used for every population, so a "win" is a
# property of the model family, not of a lucky tuning run.

FAMILY_COMPLEXITY_RANK = {
    "NaiveDecay":              1,   # naive_decay
    "RecentMedian":            1,   # recent_median
    "RollingTrendRegression":  2,   # rolling_ridge
    "CatBoost":                5,   # rolling_catboost / _tuned / _mono
}

RIDGE_PARAMS = dict(alpha=1.0, encoder_type="target", smoothing=20.0)

CATBOOST_UNTUNED_PARAMS = dict(
    iterations    = 400,
    depth         = 6,
    learning_rate = 0.05,
)

CATBOOST_TUNED_PARAMS = dict(
    iterations      = 800,
    depth           = 4,
    learning_rate   = 0.02,
    l2_leaf_reg     = 5.0,
    random_strength = 1.5,
)

CATBOOST_MONO_PARAMS = dict(
    iterations    = 400,
    depth         = 6,
    learning_rate = 0.05,
)


POPULATIONS = {}
for gen_name, gen_spec in GENERATION_SETS.items():
    for cust_name, cust_list in CUSTOMER_SETS.items():
        POPULATIONS[(gen_name, cust_name)] = build_population(gen_spec, cust_list)

NAIVE_FEATURES         = ["seg_roll_3m_median", "seg_slope_6m"]
RECENT_MEDIAN_FEATURES = ["seg_roll_3m_median"]

MODEL_REGISTRY   = {}
leaderboard_rows = []

for (gen_name, cust_name), pop_df in POPULATIONS.items():
    if len(pop_df) < 200:
        print(f"skipping {gen_name}/{cust_name}: only {len(pop_df)} rows (too thin to model)")
        continue
    print(f"\n=== population: {gen_name} × {cust_name}  (n={len(pop_df):,}) ===")

    configs = [
        # --- closures --------------------------------------------------------
        ("NaiveDecay",   "NA", naive_decay_fit_predict,
         NAIVE_FEATURES,         []),
        ("RecentMedian", "NA", recent_median_fit_predict,
         RECENT_MEDIAN_FEATURES, []),

        # --- rolling_ridge: alpha=1.0, target encoding, smoothing=20 ---------
        ("RollingTrendRegression", "Tuned",
         make_ridge_fit_predict(**RIDGE_PARAMS),
         LINEAR_FEATURES, LINEAR_CATS),

        # --- rolling_catboost: 400 / depth 6 / lr 0.05 -----------------------
        ("CatBoost", "Untuned",
         make_catboost_fit_predict(CATBOOST_UNTUNED_PARAMS),
         FULL_FEATURES, FULL_CATS),

        # --- rolling_catboost_tuned: 800 / depth 4 / lr 0.02 / l2 5 / rs 1.5 -
        ("CatBoost", "Tuned",
         make_catboost_fit_predict(CATBOOST_TUNED_PARAMS),
         FULL_FEATURES, FULL_CATS),

        # --- rolling_catboost_mono: monotone in months_on_market, dir=-1 -----
        ("CatBoost", "TunedMonotonicAge",
         make_catboost_monotone_fit_predict(
             CATBOOST_MONO_PARAMS, FULL_FEATURES,
             monotone_feature = "months_on_market",
             direction        = -1),
         FULL_FEATURES, FULL_CATS),
    ]

    # --- run every config through the backtest ---------------------------
    for family, tuned_flag, fit_fn, feats, cats in configs:
        bt, bt_preds = run_backtest(fit_fn, pop_df, feats, cats,
                                     FORECAST_HORIZON_MONTHS, return_predictions=True)
        summ = summarise_backtest(bt)
        model_name = f"{family}__{tuned_flag}__{gen_name}__{cust_name}"
        MODEL_REGISTRY[model_name] = dict(
            fit_predict_fn = fit_fn,
            features       = feats, cats = cats,
            gen_set        = gen_name, customer_set = cust_name,
            gens           = GENERATION_SETS[gen_name]["gens"],
            grades         = GENERATION_SETS[gen_name]["grades"],
            customers      = CUSTOMER_SETS[cust_name],
            family         = family, tuned = tuned_flag,
            backtest_predictions = bt_preds,
        )
        leaderboard_rows.append({"model_name": model_name, "family": family,
                                  "tuned": tuned_flag,
                                  "gen_set": gen_name, "customer_set": cust_name, **summ})
        status = f"MAE=€{summ['mean_val_MAE_eur']:.2f}" if summ["n_origins"] else "no valid origins"
        print(f"  {model_name:60s} {status}")

leaderboard = (pd.DataFrame(leaderboard_rows)
                 .sort_values("mean_val_MAE_eur")
                 .reset_index(drop=True))
print(f"\nLeaderboard: {len(leaderboard)} configs scored.")

save_df(leaderboard, "06_leaderboard", "tables")

all_backtest_preds = []
for _name, _info in MODEL_REGISTRY.items():
    _bp = _info["backtest_predictions"]
    if not _bp.empty:
        _bp = _bp.copy()
        _bp["model_name"] = _name
        all_backtest_preds.append(_bp)
all_backtest_predictions = (pd.concat(all_backtest_preds, ignore_index=True)
                            if all_backtest_preds else pd.DataFrame())
save_df(all_backtest_predictions, "07_backtest_predictions_all_models", "predictions")
print(f"Saved {len(all_backtest_predictions):,} backtest prediction rows "
      f"across {len(MODEL_REGISTRY)} trained model configs.")


# In[18]:


# def build_population(gen_spec: dict, cust_list: list) -> pd.DataFrame:
#     """
#     Build a training population DataFrame from a (gens, grades) spec and a
#     customer-type list. `grades=None` means "all grades".
#     """
#     gens   = gen_spec["gens"]
#     grades = gen_spec["grades"]
#     mask = d.generation.isin(gens) & d.customer_type.isin(cust_list)
#     if grades is not None:
#         mask &= d.appearance.astype(str).isin(grades)
#     return d[mask].copy()


# POPULATIONS = {}
# for gen_name, gen_spec in GENERATION_SETS.items():
#     for cust_name, cust_list in CUSTOMER_SETS.items():
#         POPULATIONS[(gen_name, cust_name)] = build_population(gen_spec, cust_list)

# NAIVE_FEATURES         = ["seg_roll_3m_median", "seg_slope_6m"]
# RECENT_MEDIAN_FEATURES = ["seg_roll_3m_median"]

# MODEL_REGISTRY = {}
# leaderboard_rows = []

# for (gen_name, cust_name), pop_df in POPULATIONS.items():
#     if len(pop_df) < 200:
#         print(f"skipping {gen_name}/{cust_name}: only {len(pop_df)} rows (too thin to model)")
#         continue
#     print(f"\n=== population: {gen_name} × {cust_name}  (n={len(pop_df):,}) ===")

#     # Base configs: two rule-based baselines + untuned CatBoost. Ridge is
#     # added below after tuning.
#     configs = [
#         ("NaiveDecay",    "NA", naive_decay_fit_predict,    NAIVE_FEATURES,         []),
#         ("RecentMedian",  "NA", recent_median_fit_predict,  RECENT_MEDIAN_FEATURES, []),
#         ("CatBoost", "Untuned", make_catboost_fit_predict(dict(
#             iterations=300, learning_rate=0.05, depth=6, l2_leaf_reg=3.0)),
#             FULL_FEATURES, FULL_CATS),
#     ]

#     # --- tuned Ridge -----------------------------------------------------
#     ridge_best, _, _ = tune_with_optuna(
#         pop_df, LINEAR_FEATURES, LINEAR_CATS, FORECAST_HORIZON_MONTHS,
#         build_ridge_fit_predict, suggest_ridge_params,
#         study_name=f"ridge_{gen_name}_{cust_name}")
#     if ridge_best:
#         configs.append(("RollingTrendRegression", "Tuned",
#                          build_ridge_fit_predict(ridge_best),
#                          LINEAR_FEATURES, LINEAR_CATS))

#     # --- tuned CatBoost + monotonic-age variant --------------------------
#     cb_best, _, _ = tune_with_optuna(
#         pop_df, FULL_FEATURES, FULL_CATS, FORECAST_HORIZON_MONTHS,
#         build_catboost_fit_predict, suggest_catboost_params,
#         study_name=f"catboost_{gen_name}_{cust_name}")
#     if cb_best:
#         configs.append(("CatBoost", "Tuned",
#                          build_catboost_fit_predict(cb_best),
#                          FULL_FEATURES, FULL_CATS))
#         configs.append(("CatBoost", "TunedMonotonicAge",
#                          make_catboost_monotone_fit_predict(cb_best, FULL_FEATURES),
#                          FULL_FEATURES, FULL_CATS))

#     # --- run every config through the backtest ---------------------------
#     for family, tuned_flag, fit_fn, feats, cats in configs:
#         bt, bt_preds = run_backtest(fit_fn, pop_df, feats, cats,
#                                      FORECAST_HORIZON_MONTHS, return_predictions=True)
#         summ = summarise_backtest(bt)
#         model_name = f"{family}__{tuned_flag}__{gen_name}__{cust_name}"
#         MODEL_REGISTRY[model_name] = dict(
#             fit_predict_fn = fit_fn,
#             features       = feats, cats = cats,
#             gen_set        = gen_name, customer_set = cust_name,
#             gens           = GENERATION_SETS[gen_name]["gens"],
#             grades         = GENERATION_SETS[gen_name]["grades"],
#             customers      = CUSTOMER_SETS[cust_name],
#             family         = family, tuned = tuned_flag,
#             backtest_predictions = bt_preds,
#         )
#         leaderboard_rows.append({"model_name": model_name, "family": family,
#                                   "tuned": tuned_flag,
#                                   "gen_set": gen_name, "customer_set": cust_name, **summ})
#         status = f"MAE=€{summ['mean_val_MAE_eur']:.2f}" if summ["n_origins"] else "no valid origins"
#         print(f"  {model_name:60s} {status}")

# leaderboard = (pd.DataFrame(leaderboard_rows)
#                  .sort_values("mean_val_MAE_eur")
#                  .reset_index(drop=True))
# print(f"\nLeaderboard: {len(leaderboard)} configs scored.")

# save_df(leaderboard, "06_leaderboard", "tables")

# all_backtest_preds = []
# for _name, _info in MODEL_REGISTRY.items():
#     _bp = _info["backtest_predictions"]
#     if not _bp.empty:
#         _bp = _bp.copy()
#         _bp["model_name"] = _name
#         all_backtest_preds.append(_bp)
# all_backtest_predictions = (pd.concat(all_backtest_preds, ignore_index=True)
#                             if all_backtest_preds else pd.DataFrame())
# save_df(all_backtest_predictions, "07_backtest_predictions_all_models", "predictions")
# print(f"Saved {len(all_backtest_predictions):,} backtest prediction rows "
#       f"across {len(MODEL_REGISTRY)} trained model configs.")


# ### 8.1 Leaderboard — top 25 (Plotly, interactive)

# In[19]:


top = leaderboard.dropna(subset=["mean_val_MAE_eur"]).sort_values("mean_val_MAE_eur").head(25)
fig = px.bar(top.iloc[::-1], x="mean_val_MAE_eur", y="model_name", orientation="h",
             color="family",
             title="Top 25 configs by 2-month-ahead validation MAE (lower is better)")
fig.update_layout(height=650, xaxis_title="Mean validation MAE (EUR)",
                  yaxis_title="", margin=dict(l=320))
fig.show()
save_fig(fig, "08_leaderboard_top25")


# ### 8.2 Overfitting diagnostic per family
# 
# The `overfit_gap_pct` measures how much larger the `out-of-sample` error is than
# the `in-sample error`, relative to the `in-sample error`:
# 
#     overfit_gap_pct = (validation_MAE - training_MAE) / training_MAE × 100%
# 
# 
# A **0% gap** means training and validation MAE are equal. A **+135% gap** means
# validation error is 2.35× the training error. The metric is expressed
# relative to `training_MAE` so that overfitting can be compared across
# populations with very different price levels and error scales.
# 
# 
# We divide by `training_MAE` rather than using the raw difference because
# populations can have very different price levels and error scales. For example:
# 
# | Segment | train MAE | val MAE | raw diff | relative gap |
# |---|---:|---:|---:|---:|
# | Cheap (Gen 8 B2C) | €8 | €20 | €12 | **+150%** |
# | Expensive (Gen 11 B2B) | €60 | €150 | €90 | **+150%** |
# 
# Looking only at the raw difference, the expensive segment appears much worse
# (€90 vs €12). But relative to its in-sample error, the two models show the same
# degree of deterioration.
# 
# Dividing by `train_MAE` therefore puts populations on a common scale:
# 
# > **"How many times larger is my out-of-sample error than my in-sample error?"**
# 
# That is the relevant question for diagnosing whether a model is **learning a
# general pattern or memorising the training window**.
# 
# The diagnostic is important because a low validation MAE alone does not tell
# us whether a model is stable. A model can achieve a strong validation score
# while still showing a large gap between what it learned in-sample and what it
# can generalise out-of-sample.
# 
# For CatBoost, the **monotonic-age constraint is an important lever for reducing
# this gap** on thin segments. It removes the ability to fit unrealistic
# age–price wiggles, typically increasing training error slightly while making
# the model more stable out-of-sample.
# 
# The key interpretation is therefore:
# 
# > **Training MAE tells us how closely the model fits the data it has seen;
# > `overfit_gap_pct` tells us how much of that fit fails to carry forward.**
# 
# The metric is calculated from the per-origin `train_MAE` and `val_MAE` values
# in `summarise_backtest(bt)` and stored in the `leaderboard` as
# `overfit_gap_pct`. 

# In[20]:


fam_gap = (leaderboard.groupby(["family", "tuned"])["mean_overfit_gap_pct"]
             .mean().reset_index())
fam_gap["label"] = fam_gap.family + " (" + fam_gap.tuned + ")"
fig = px.bar(fam_gap.sort_values("mean_overfit_gap_pct"),
             x="mean_overfit_gap_pct", y="label", orientation="h",
             title="Mean overfit gap by model family (lower is better)")
fig.add_vline(x=0, line_color="black", line_width=1)
fig.update_layout(height=380,
                  xaxis_title="Mean overfit gap % (validation MAE vs training MAE)")
fig.show()
save_fig(fig, "09_overfit_gap_by_family")


# ## 9. Winner selection — routing each cell automatically
# 
# We do **not** crown one `best model` for everything. Instead, the router selects
# one model independently for each forecast cell:
# 
#     generation ∈ {8, 10, 11} × grade ∈ {A, B, C} × customer_type ∈ {B2B, B2C}
# 
# This gives **3 × 3 × 2 = 18 forecast cells** and therefore up to **18
# independent routing decisions**.
# 
# ### Eligibility and cell-level scoring
# 
# A model is **eligible** only if its training population covers all three
# dimensions of the cell:
# 
# - **Generation:** the model was trained on that generation or on a pooled
#   population that includes it.
# - **Grade:** the training population includes the grade, or uses all grades.
# - **Customer:** the training population includes that customer type, either
#   directly or through a combined population.
# 
# Each eligible model is then scored using its **existing rolling-backtest
# predictions**, filtered to the exact `(generation, grade, customer_type)` cell.
# The router does not re-fit models.
# 
# The score is the cell-level MAE:
# 
#     cell_MAE = mean_absolute_error(actual_price, predicted_price)
# 
# This is important because a model can perform well across its full training
# population but perform poorly on a particular slice. The router therefore
# selects based on the performance that actually matters for the forecast cell.
# 
# Models with fewer than **3 backtest observations** in a cell are excluded. This
# prevents a model from "winning" based on only one or two observations.
# 
# ### Simplicity bias
# 
# The router does not automatically select the model with the absolute lowest
# MAE. With `SIMPLICITY_TOLERANCE_PCT = 5`, every model within **5% of the best
# cell MAE** is considered competitive:
# 
#     best_mae   = scored_df.cell_MAE_eur.min()
#     within_tol = scored_df[
#         scored_df.cell_MAE_eur <= best_mae * (1 + 5 / 100)
#     ]
# 
# Among these models, the router chooses the simplest family:
# 
#     NaiveDecay / RecentMedian → 0
#     Ridge                    → 1
#     CatBoost                 → 2
# 
# Ties on complexity are broken by the lower cell MAE.
# 
# The principle is therefore:
# 
# > **If a simpler model is within 5% of the best observed MAE, prefer the
# > simpler model.**
# 
# This prevents a more complex model from being selected for a very small
# performance improvement that may simply reflect noise in a limited backtest.
# 
# ### Why route per cell?
# 
# Different cells can have very different amounts of data and different
# price dynamics. A pooled model can benefit from more observations, while a
# specialised model can better capture behaviour specific to a generation,
# grade, or customer type.
# 
# Routing each of the **18 cells independently** therefore lets the system
# automatically choose between **pooling and specialisation** based on
# out-of-sample evidence rather than assuming one strategy will work everywhere.
# 
# The final routing logic is:
# 
# 1. **Find eligible models** that cover the cell.
# 2. **Score them on the cell's own backtest observations.**
# 3. **Remove models with fewer than 3 observations.**
# 4. **Find the lowest cell MAE.**
# 5. **Keep models within 5% of that MAE.**
# 6. **Choose the simplest surviving family**, breaking ties with MAE.
# 7. Record the winner, cell MAE, candidate count, and number of backtest
#    observations.
# 
# If no model has enough valid backtest observations for a cell, the router
# **does not fabricate a winner**; it reports the cell as unresolved.
# ```
# 

# 

# In[21]:


FAMILY_COMPLEXITY_RANK = {
    "NaiveDecay": 0, "RecentMedian": 0,     # simplest
    "RollingTrendRegression": 1,            # middle
    "CatBoost": 2,                          # richest
}


def population_covers_cell(info, generation, grade_label, customer_type):
    """Does this model's training population cover this forecast cell?"""
    gen_ok   = generation in info["gens"]
    grade_ok = info["grades"] is None or grade_label in info["grades"]
    cust_ok  = customer_type in info["customers"]
    return gen_ok and grade_ok and cust_ok


def score_config_on_cell(name, generation, grade_label, customer_type):
    """MAE on the cell's own backtest rows only (not the whole population)."""
    preds = MODEL_REGISTRY[name]["backtest_predictions"]
    if preds.empty:
        return np.nan, 0
    cell = preds[(preds.generation == generation)
                 & (preds.appearance.astype(str) == grade_label)
                 & (preds.customer_type == customer_type)]
    if len(cell) < 3:
        return np.nan, len(cell)
    return mean_absolute_error(cell.total_price, cell.pred_price), len(cell)


ROUTING_TABLE = {}   # (generation, grade, customer_type) → model_name
routing_rows = []
for generation in TARGET_GENERATIONS:
    for grade_label in TARGET_GRADES:
        for customer_type in ["B2B", "B2C"]:
            elig = [n for n, info in MODEL_REGISTRY.items()
                    if population_covers_cell(info, generation, grade_label, customer_type)]
            scored = []
            for name in elig:
                mae, n = score_config_on_cell(name, generation, grade_label, customer_type)
                if not np.isnan(mae):
                    scored.append((name, mae, n,
                                   FAMILY_COMPLEXITY_RANK.get(MODEL_REGISTRY[name]["family"], 2)))
            if not scored:
                print(f"WARNING: no scoreable config for Gen {generation} / "
                      f"{grade_label} / {customer_type}")
                continue

            scored_df = pd.DataFrame(scored,
                                      columns=["model_name", "cell_MAE_eur", "n_obs", "complexity_rank"])
            best_mae   = scored_df.cell_MAE_eur.min()
            within_tol = scored_df[scored_df.cell_MAE_eur <= best_mae * (1 + SIMPLICITY_TOLERANCE_PCT / 100)]
            winner     = within_tol.sort_values(["complexity_rank", "cell_MAE_eur"]).iloc[0]

            ROUTING_TABLE[(generation, grade_label, customer_type)] = winner.model_name
            routing_rows.append({
                "generation": generation, "grade": grade_label, "customer_type": customer_type,
                "winner": winner.model_name,
                "cell_MAE_eur": round(winner.cell_MAE_eur, 2),
                "n_candidates": len(scored_df),
                "n_backtest_obs": int(winner.n_obs),
            })

routing_summary = pd.DataFrame(routing_rows)
print("Automatic routing — winner per forecast cell\n")
print(routing_summary.to_string(index=False))

save_df(routing_summary, "10_routing_table", "tables")


# ### 9.1 Reading the routing table
# 
# **What we see.** The 18-cell routing table shows that no single training
# population or model dominates everywhere:
# 
# - **Pooled `AllGen` models win 8/18 cells** — a plurality, but not a majority.
# - **Gen 8 uses its own generation-specific training in 5/6 cells**; only
#   Grade A / B2B routes to the pooled model. This indicates that Gen 8's price
#   trajectory is sufficiently different that pooling generally hurts
#   out-of-sample performance.
# - **Ridge wins 5/18 cells**, and all five are **thin B2C segments**, where the
#   simpler, more regularised model is more stable.
# - **`gen11_B` wins 1 cell** — Gen 11 / Grade B / B2B — showing that a
#   grade-restricted population can add value when the backtest supports it.
# - The remaining cells are covered by the other eligible CatBoost
#   configurations.
# 
# **What this means for the business.** The delivered pricing system is **one
# explainable routing rule**, not 18 independently hand-tuned models:
# 
# > **Default:** use pooled CatBoost.  
# > **Exception:** Gen 8 mostly uses its own generation-specific model.  
# > **Exception:** thin B2C cells use Ridge.  
# > **Exception:** Gen 11 Grade B / B2B uses a grade-restricted model.
# 
# The important point is that these exceptions are **data-driven**: each is
# selected from out-of-sample backtest performance under the same routing rule.
# Nothing is manually assigned to a cell.

# In[22]:


route_display = routing_summary.copy()
route_display["model_short"] = (route_display.winner
                                  .str.replace("__NA", "", regex=False)
                                  .str.replace("RollingTrendRegression__Tuned", "Ridge Tuned", regex=False)
                                  .str.replace("CatBoost__TunedMonotonicAge", "CatBoost Monotone", regex=False)
                                  .str.replace("CatBoost__Tuned", "CatBoost Tuned", regex=False)
                                  .str.replace("CatBoost__Untuned", "CatBoost Untuned", regex=False))

fig = go.Figure(data=[go.Table(
    header=dict(values=["Gen", "Grade", "Channel", "Routed model", "Cell MAE (€)", "n_obs"],
                fill_color="#1f3a6e", font=dict(color="white"), align="left"),
    cells=dict(values=[
        route_display.generation,
        route_display.grade,
        route_display.customer_type,
        route_display.model_short,
        route_display.cell_MAE_eur,
        route_display.n_backtest_obs,
    ], align="left", fill_color="#f4f7fb"))
])
fig.update_layout(height=650, title="Routed model per (generation × grade × channel) cell")
fig.show()
save_fig(fig, "10b_routing_table_visual")


# ## 10. Conformal prediction — uncertainty on every forecast
# 
# Every routed point forecast is accompanied by an **80% prediction interval**.
# The point forecast answers *"what price do we expect?"*; conformal prediction
# adds *"how much uncertainty should we attach to that number?"*
# 
# For example, instead of only predicting **€412**, the system may return:
# 
# > **€412 with an 80% interval of €363–€461.**
# 
# The key advantage of conformal prediction is that it does not require the
# model residuals to be normally distributed or the underlying model to be
# correctly specified. It uses a held-out calibration window to measure how the
# model actually performs and converts those errors into an interval.
# 
# ### Why conformal prediction?
# 
# Our pricing errors are neither constant nor necessarily Gaussian, and the
# market changes over time. A simple `prediction ± 1.28 × σ` interval would
# therefore be unreliable across different price levels and market regimes.
# 
# Conformal prediction gives us a model-agnostic way to construct uncertainty
# intervals from **observed out-of-sample errors**, while the additional
# weighting and adaptation make the intervals more relevant to a depreciating,
# changing market.
# 
# ### The three-layer approach
# 
# We use three complementary layers:
# 
# 1. **Split conformal** — provides the basic finite-sample calibration mechanism.
# 2. **NexCP recency weighting** — gives more weight to recent residuals because
#    older market behaviour may no longer be representative.
# 3. **Adaptive Conformal Inference (ACI)** — updates the interval as new
#    observations arrive and the market drifts.
# 
# #### 1. Split conformal — the base layer
# 
# The model is fitted on a **proper training window** and evaluated on a
# separate **calibration window** that it has not seen.
# 
# For each calibration observation we calculate a relative residual:
# 
#     score = |actual_price - predicted_price| / predicted_price
# 
# The required quantile of these scores becomes the interval's relative
# half-width.
# 
# For example, if the calibrated half-width is `0.12`, the prediction interval
# is approximately:
# 
#     prediction × [1 - 0.12, 1 + 0.12]
# 
# So a €500 prediction gives an interval of approximately **€440–€560**.
# 
# Using relative errors rather than absolute euros is important because the
# catalogue contains very different price levels. A fixed €50 interval would
# be large for a €150 device but small for a €900 device.
# 
# #### 2. NexCP — make calibration recency-aware
# 
# Standard split conformal treats all calibration observations equally. That is
# less appropriate for a depreciating market: a residual from 11 months ago may
# tell us less about today's uncertainty than a residual from last month.
# 
# We therefore use **exponentially decaying weights**:
# 
#     weight = 0.5 ** (age_months / half_life_months)
# 
# With a **3-month half-life**:
# 
# - 3 months ago → weight **0.50**
# - 6 months ago → weight **0.25**
# - 9 months ago → weight **0.125**
# 
# Recent residuals therefore have more influence on the conformal quantile, making
# the interval responsive to the current pricing regime.
# 
# The resulting `rel_half_width` is the percentage uncertainty reported for the
# cell.
# 
# #### 3. ACI — adapt to market drift
# 
# Recency weighting is still calibrated from a fixed historical window. **ACI
# adds an online adjustment** as new observations arrive.
# 
# After each new observed sale, the system records whether the prediction
# interval covered the actual price:
# 
# - **Miss:** the interval becomes wider.
# - **Cover:** the interval becomes slightly narrower.
# 
# The effective miscoverage level is updated as:
# 
#     alpha_(t+1) = alpha_t
#                  + gamma × ((1 - target_coverage) - error_t)
# 
# where `error_t` is `1` for a miss and `0` for a covered observation.
# 
# With an **80% target**, the desired long-run miss rate is 20%. ACI therefore
# continuously adjusts the interval towards the requested coverage as market
# conditions change.
# 
# The learning rate `gamma` controls responsiveness: a larger value adapts
# faster but is noisier; a smaller value is smoother but slower to react.
# 
# On a **fresh run with no new observations yet**, ACI has no history to learn
# from, so it starts from the static NexCP interval.
# 
# ### What the conformal output reports
# 
# For each forecast cell, `conf_df` records:
# 
# | Column | Meaning |
# |---|---|
# | `interval_±%` | Relative prediction half-width, e.g. `12.34%` |
# | `target` | Target coverage, e.g. `0.80` |
# | `empirical_wtd` | Weighted calibration coverage |
# | `n_calib` | Number of calibration observations |
# | `routed_model` | Model selected by §9 |
# 
# Calibration cells require at least **10 observations**; otherwise the interval
# is not considered sufficiently supported and the cell is skipped.
# 
# The `empirical_wtd` value provides a useful diagnostic. If the target is 80%
# but a cell has weighted empirical coverage of only 62%, the interval is
# under-covering that cell and should be investigated.
# 
# ### The three layers in one view
# 
# | Layer | Purpose |
# |---|---|
# | **Split conformal** | Converts held-out residuals into a calibrated prediction interval |
# | **NexCP weighting** | Gives more influence to recent market behaviour |
# | **ACI** | Adjusts coverage online as the market changes |
# 
# The important architectural point is that conformal prediction is **model
# agnostic**. It wraps whatever model routes to the cell — Ridge, CatBoost,
# or another eligible model — and provides an uncertainty estimate alongside
# the point forecast.

# In[23]:


def nexcp_quantile(scores, weights, coverage, w_test=1.0):
    """
    Weighted split-conformal quantile. Returns the smallest score s_(k) such
    that the cumulative weight of scores ≤ s_(k) is at least
        coverage × (sum_i w_i + w_test) − w_test.
    """
    scores  = np.asarray(scores,  dtype=float)
    weights = np.asarray(weights, dtype=float)
    n = len(scores)
    if n == 0:
        return float("inf")
    order = np.argsort(scores)
    s_sorted, w_sorted = scores[order], weights[order]
    total_w = w_sorted.sum() + w_test
    target  = max(coverage * total_w - w_test, 0.0)
    cum_w   = np.cumsum(w_sorted)
    idx     = min(int(np.searchsorted(cum_w, target, side="left")), n - 1)
    return float(s_sorted[idx])


@dataclass
class ACIConformal:
    """
    Adaptive Conformal Inference per cell (Gibbs & Candès 2021).
    Tracks long-run coverage and adapts the effective miscoverage alpha_t
    online, so coverage stays near target under distribution drift.
    """
    target_coverage: float = 0.80
    gamma: float = 0.01
    alpha_t: float = field(init=False)
    score_history: list = field(default_factory=list)
    coverage_history: list = field(default_factory=list)
    q: float = 0.0

    def __post_init__(self):
        self.alpha_t = 1.0 - self.target_coverage

    def initialize(self, scores, q0=None):
        self.score_history = [float(s) for s in scores]
        self.coverage_history = []
        if q0 is not None:
            self.q = float(q0)
        else:
            self.q = nexcp_quantile(np.asarray(self.score_history),
                                     np.ones(len(self.score_history)),
                                     1.0 - self.alpha_t)

    def update(self, new_score):
        """Feed a newly observed residual. Returns whether the interval covered."""
        was_covered = bool(new_score <= self.q)
        err = 0.0 if was_covered else 1.0
        self.alpha_t += self.gamma * ((1.0 - self.target_coverage) - err)
        self.alpha_t = float(np.clip(self.alpha_t, 1e-3, 1 - 1e-3))
        self.score_history.append(float(new_score))
        self.coverage_history.append(1 if was_covered else 0)
        self.q = nexcp_quantile(np.asarray(self.score_history),
                                 np.ones(len(self.score_history)),
                                 1.0 - self.alpha_t)
        return was_covered

    def long_run_coverage(self):
        return float(np.mean(self.coverage_history)) if self.coverage_history else float("nan")


def fit_conformal_for_cell(generation, grade_label, customer_type,
                            coverage=CONFORMAL_TARGET_COVERAGE,
                            calib_months=CONFORMAL_CALIB_MONTHS,
                            half_life_months=CONFORMAL_HALF_LIFE_MONTHS):
    """
    Calibrate a conformal interval for a routed cell:
      1. Refit the routed model on data up to the calibration window.
      2. Measure relative residuals on the calibration window.
      3. Return the recency-weighted NexCP quantile of those residuals.
    """
    model_name = ROUTING_TABLE.get((generation, grade_label, customer_type))
    if model_name is None:
        return None
    info = MODEL_REGISTRY[model_name]

    pop_df = build_population({"gens": info["gens"], "grades": info["grades"]},
                               info["customers"])
    horizon_df = add_segment_dynamics(pop_df, horizon=FORECAST_HORIZON_MONTHS)

    calib_start = (LAST_DATA_MONTH - pd.DateOffset(months=calib_months)).to_period("M").to_timestamp()
    feats, cats = info["features"], info["cats"]
    proper = horizon_df[horizon_df.sale_date < calib_start].dropna(subset=feats + ["log_price"])
    calib  = horizon_df[(horizon_df.sale_date >= calib_start)
                         & (horizon_df.sale_date <= LAST_DATA_MONTH)].dropna(subset=feats + ["log_price"])
    if len(proper) < 30 or len(calib) < 10:
        print(f"  Gen {generation}/{grade_label}/{customer_type}: not enough data for calibration")
        return None

    _, calib_pred_log = info["fit_predict_fn"](proper, calib, feats, cats)
    calib_pred_price  = np.expm1(calib_pred_log)
    y_calib           = calib.total_price.values

    scores = np.abs(y_calib - calib_pred_price) / calib_pred_price

    # Recency weighting: exponential decay with half-life in months.
    rho = 0.5 ** (1.0 / half_life_months)
    age_months = (LAST_DATA_MONTH - calib.sale_date).dt.days.values / 30.44
    weights = rho ** age_months
    effective_n = float(weights.sum() ** 2 / (weights ** 2).sum())

    rel_half_width = nexcp_quantile(scores, weights, coverage, w_test=1.0)

    return dict(
        model_name       = model_name,
        rel_half_width   = rel_half_width,
        n_calib          = len(calib),
        coverage_target  = coverage,
        empirical_coverage_unweighted = float(np.mean(scores <= rel_half_width)),
        empirical_coverage_weighted   = float(np.sum(weights * (scores <= rel_half_width))
                                               / np.sum(weights)),
        effective_n      = effective_n,
        half_life_months = half_life_months,
        score_kind       = "rel_to_pred",
    )


CONFORMAL_TABLE = {}
ACI_TABLE = {}
for generation in TARGET_GENERATIONS:
    for grade_label in TARGET_GRADES:
        for customer_type in ["B2B", "B2C"]:
            conf = fit_conformal_for_cell(generation, grade_label, customer_type)
            if conf:
                key = (generation, grade_label, customer_type)
                CONFORMAL_TABLE[key] = conf
                aci = ACIConformal(target_coverage=conf["coverage_target"], gamma=0.01)
                aci.initialize([conf["rel_half_width"]], q0=conf["rel_half_width"])
                ACI_TABLE[key] = aci

# Print the conformal intervals for every cell
conf_rows = []
for (gen, grade, ct), c in CONFORMAL_TABLE.items():
    conf_rows.append({
        "cell": f"Gen{gen} {grade} / {ct}",
        "interval_±%":  round(c["rel_half_width"] * 100, 2),
        "target":       c["coverage_target"],
        "empirical_wtd": round(c["empirical_coverage_weighted"], 3),
        "n_calib":      c["n_calib"],
        "routed_model": c["model_name"],
    })
conf_df = pd.DataFrame(conf_rows).sort_values("interval_±%")
print("\nConformal interval widths per cell (target 80% coverage):")
print(conf_df.to_string(index=False))

save_df(conf_df, "11_conformal_intervals", "tables")
save_json({f"{g}|{gr}|{ct}": v for (g, gr, ct), v in CONFORMAL_TABLE.items()},
          "12_conformal_table_raw", "tables")
save_model(ACI_TABLE, "13_aci_trackers_all_cells")


# In[24]:


fig = px.bar(conf_df.sort_values("interval_±%"),
             x="interval_±%", y="cell", orientation="h",
             color="empirical_wtd",
             title="Conformal 80% interval half-width per cell")
fig.update_layout(height=600, xaxis_title="Relative half-width (%)")
fig.show()
save_fig(fig, "14_conformal_interval_widths")


def predict_interval(generation, grade_label, customer_type, pred_price, use_aci=True):
    """
    Build an interval for a point prediction.
      use_aci=True  → adaptive q from the ACI tracker (if it has updates)
      use_aci=False → static NexCP q from the calibration
    Returns (lower, upper, q_used).
    """
    key = (generation, grade_label, customer_type)
    conf = CONFORMAL_TABLE.get(key)
    if conf is None:
        raise KeyError(f"No conformal calibration for {key}")
    if use_aci and key in ACI_TABLE and ACI_TABLE[key].coverage_history:
        q = ACI_TABLE[key].q
    else:
        q = conf["rel_half_width"]
    return pred_price * (1 - q), pred_price * (1 + q), q


def update_aci(generation, grade_label, customer_type, y_true, pred_price):
    """
    Feed a realized (y_true, pred_price) pair to the ACI tracker after each new
    observation. Returns whether the previous interval covered.

    Wire this into the monthly close process to keep the interval calibrated.
    """
    key = (generation, grade_label, customer_type)
    if key not in ACI_TABLE:
        return None
    score = abs(y_true - pred_price) / pred_price
    return ACI_TABLE[key].update(score)

print("\nConformal + ACI ready. Call update_aci(...) as new actuals arrive.")


# ## 11. Task 1 — What can we expect to sell these for in October?
# 
# The backtest in answers **"how well would the models have predicted the
# past?"** This section answers the live question: **"what do we expect to sell
# these devices for in October?"**
# 
# We build one **synthetic October row** for each:
# 
#     generation × storage × grade × customer_type
# 
# Each row receives the latest information available **through August**, is
# routed to the winning model, receives its **80% conformal prediction
# interval**, and is then compared with recent Jun–Aug selling prices
# as a sanity check.
# 
# ### Why use August statistics?
# 
# The forecasting horizon is **2 months**. Therefore, an October prediction
# should use information available at the end of August — exactly the
# information a real October forecast would have.
# 
# `add_segment_dynamics` is designed for historical training rows. For a row
# dated month `M`, it deliberately computes features only from data available
# up to `M - horizon`. For example:
# 
#     August training row + 2-month horizon → statistics as of June
# 
# That is correct for backtesting because the August price is treated as the
# future target.
# 
# For the actual October forecast, however, we are not trying to simulate an
# August historical row. We already know the market through August and want to
# use that information directly:
# 
#     October forecast → latest observed statistics as of August
# 
# Using `add_segment_dynamics` in the wrong context could therefore shift the
# information window backwards and make the October forecast effectively
# longer-horizon than intended.
# 
# ### `latest_segment_stats` — the inference-time feature calculation
# 
# `latest_segment_stats(base_df, as_of_month)` calculates the most recent
# segment statistics directly as of the specified month, without applying the
# forecast horizon.
# 
# For `as_of_month = August`, it provides:
# 
# - `seg_roll_3m_median` — median price across **Jun–Aug**;
# - `seg_roll_6m_median` — median price across **Mar–Aug**;
# - `seg_momentum_3m` — recent 3-month level relative to the 6-month level;
# - `seg_slope_6m` — OLS slope of log median price over the last 6 months;
# - `seg_prev_month_median` — the latest observed segment median.
# 
# These are exactly the **August-shaped inputs** expected by a model trained to
# forecast two months ahead.
# 
# The distinction is:
# 
# | Situation | Information used | Function |
# |---|---|---|
# | Historical August row in backtest | Data available through June | `add_segment_dynamics(..., horizon=2)` |
# | Actual October forecast | Data available through August | `latest_segment_stats(..., as_of=August)` |
# 
# This distinction prevents **information-window leakage or horizon mismatch**:
# the model receives exactly the type of information it was trained to use.
# 
# ### What `build_forecast_rows` creates
# 
# The forecast grid is the Cartesian product of:
# 
# - every observed `(generation, storage_gb)` combination in the target
#   generations `{8, 10, 11}`;
# - **3 grades:** A, B, C;
# - **2 customer types:** B2B, B2C.
# 
# Therefore:
# 
#     forecast rows = number of generation × storage combinations × 3 × 2
# 
# Each synthetic row contains the device, calendar, interaction, and segment
# features required by the routed model. Generation-level values such as launch
# price are taken from the observed data, while fields such as `sale_country`
# and `color` use the generation-level mode.
# 
# The key step is merging the latest segment statistics:
# 
#     forecast_rows = rows.merge(
#         latest_seg,
#         on=SEG_KEYS,
#         how="left"
#     )
# 
# A segment with no recent history therefore remains visible with missing
# segment features rather than being silently removed. This makes coverage
# gaps explicit and allows the downstream model to handle or flag them.
# 
# ### The downstream flow
# 
# Once the October forecast rows are built:
# 
# 1. **Route** each row using `ROUTING_TABLE[(generation, grade, customer_type)]`.
# 2. **Predict** using the selected model.
# 3. **Attach the 80% conformal interval** using the cell-specific
#    `rel_half_width`.
# 4. **Compare with Jun–Aug actual selling prices** as a sanity and audit check.
# 
# The final output is therefore not just a price. For every sellable
# combination we have:
# 
# > **October point forecast + 80% uncertainty interval + recent observed
# > price reference + routed model.**
# 
# This makes the forecast both **actionable and auditable**.
# 
# ### One-sentence summary
# 
# > **`latest_segment_stats` captures the market's last observed state in August;
# > `build_forecast_rows` turns that state into synthetic October scenarios; and
# > the routing, prediction, and conformal layers turn each scenario into an
# > auditable October price forecast with an 80% prediction interval.**

# In[ ]:





# In[25]:


# def latest_segment_stats(base_df, as_of_month, keys=SEG_KEYS):
#     """Segment statistics as they stood at the end of `as_of_month`."""
#     seg_month = (base_df.groupby(keys + ["sale_month"]).total_price
#                     .median().rename("median").reset_index()
#                     .sort_values(keys + ["sale_month"]))
#     seg_month["log_med"] = np.log(seg_month["median"])

#     rows = []
#     for key, g in seg_month.groupby(keys):
#         g = g[g.sale_month <= as_of_month].sort_values("sale_month")
#         if g.empty:
#             continue
#         last3, last6 = g.tail(3), g.tail(6)
#         roll_3m = last3["median"].median()
#         roll_6m = last6["median"].median()
#         slope = (np.polyfit(np.arange(len(last6)), last6["log_med"].values, 1)[0]
#                  if len(last6) >= 3 else 0.0)
#         row = dict(zip(keys, key))
#         row.update(seg_prev_month_median=g["median"].iloc[-1],
#                    seg_roll_3m_median=roll_3m, seg_roll_6m_median=roll_6m,
#                    seg_momentum_3m=(roll_3m / roll_6m - 1) if roll_6m else 0.0,
#                    seg_slope_6m=slope)
#         rows.append(row)
#     return pd.DataFrame(rows)


# def build_forecast_rows(base_df, target_date=FORECAST_MONTH, target_gens=TARGET_GENERATIONS):
#     """One synthetic row per (generation × storage × grade × customer_type)."""
#     as_of = LAST_DATA_MONTH.to_period("M").to_timestamp()
#     scope = base_df[base_df.generation.isin(target_gens)]
#     latest_seg = latest_segment_stats(scope, as_of)

#     combos = (scope[["generation", "storage_gb"]]
#               .drop_duplicates()
#               .sort_values(["generation", "storage_gb"]))
#     release_map = scope.groupby("generation").release_date.min().to_dict()
#     launch_map  = scope.groupby("generation").launch_price.median().to_dict()
#     country_mode = scope.groupby("generation").sale_country.agg(
#         lambda s: s.mode().iloc[0] if not s.mode().empty else "FRA").to_dict()
#     color_mode   = scope.groupby("generation").color.agg(
#         lambda s: s.mode().iloc[0] if not s.mode().empty else "Black").to_dict()

#     GRADE_ORDER = {"Grade A": 0, "Grade B": 1, "Grade C": 2}
#     rows = []
#     for _, c in combos.iterrows():
#         for grade_label, grade_ord in GRADE_ORDER.items():
#             for ct in ["B2B", "B2C"]:
#                 rel = release_map[c.generation]
#                 rows.append(dict(
#                     generation=c.generation, storage_gb=c.storage_gb, grade_ord=grade_ord,
#                     appearance=grade_label, customer_type=ct,
#                     age_months=(target_date - rel).days / 30.44,
#                     log_launch_price=np.log1p(launch_map[c.generation]),
#                     ym_idx=(target_date.year - MIN_DATE.year) * 12 + (target_date.month - MIN_DATE.month),
#                     gen_grade=f"{c.generation}_{grade_label}",
#                     channel_grade=f"{ct}_{grade_label}",
#                     gen_storage=f"{c.generation}_{c.storage_gb}",
#                     gen_customer=f"{c.generation}_{ct}",
#                     storage_appearance=f"{c.storage_gb}_{grade_label}",
#                     sale_country=country_mode[c.generation],
#                     color=color_mode[c.generation],
#                     trend_idx=(target_date.year - MIN_DATE.year) * 12 + (target_date.month - MIN_DATE.month),
#                     week=int(target_date.isocalendar()[1]),
#                     month_sin=np.sin(2 * np.pi * target_date.month / 12),
#                     month_cos=np.cos(2 * np.pi * target_date.month / 12),
#                     dow_sin=np.sin(2 * np.pi * target_date.dayofweek / 7),
#                     dow_cos=np.cos(2 * np.pi * target_date.dayofweek / 7),
#                 ))



#     return pd.DataFrame(rows).merge(latest_seg, on=SEG_KEYS, how="left")


# forecast_rows = build_forecast_rows(d)
# print(f"Built {len(forecast_rows)} forecast rows for {FORECAST_MONTH.date()}.")


# In[26]:


def latest_segment_stats(
    base_df,
    as_of_month,
    keys=SEG_KEYS,
):
    """
    Calculate point-in-time segment dynamics as of `as_of_month`.

    Only observations with sale_month <= as_of_month are used.

    Returns one row per segment that has historical observations by the
    cutoff date.

    Features:
        seg_prev_month_median
        seg_roll_3m_median
        seg_roll_6m_median
        seg_momentum_3m
        seg_slope_6m

    Notes
    -----
    This function intentionally does NOT fabricate statistics for segments
    that have never appeared historically. Such segments are handled by
    build_forecast_rows() using hierarchical fallbacks.
    """

    as_of_month = (
        pd.Timestamp(as_of_month)
        .to_period("M")
        .to_timestamp()
    )

    required_cols = set(keys) | {
        "sale_month",
        "total_price",
    }

    missing = required_cols - set(base_df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    # ============================================================
    # 1. Restrict strictly to information available at cutoff
    # ============================================================

    hist = base_df[
        base_df["sale_month"] <= as_of_month
    ].copy()

    if hist.empty:
        return pd.DataFrame(
            columns=keys + [
                "seg_prev_month_median",
                "seg_roll_3m_median",
                "seg_roll_6m_median",
                "seg_momentum_3m",
                "seg_slope_6m",
            ]
        )

    # ============================================================
    # 2. Monthly segment median
    # ============================================================

    seg_month = (
        hist.groupby(
            list(keys) + ["sale_month"],
            observed=True,
        )["total_price"]
        .median()
        .rename("median")
        .reset_index()
        .sort_values(
            list(keys) + ["sale_month"]
        )
    )

    seg_month["log_med"] = np.log(
        seg_month["median"].clip(lower=1e-12)
    )

    # ============================================================
    # 3. Calculate dynamics segment by segment
    # ============================================================

    rows = []

    for key, g in seg_month.groupby(
        list(keys),
        observed=True,
    ):

        g = (
            g.sort_values("sale_month")
            .reset_index(drop=True)
        )

        if g.empty:
            continue

        # --------------------------------------------------------
        # Latest observed month
        # --------------------------------------------------------

        latest_median = g["median"].iloc[-1]

        # --------------------------------------------------------
        # Last 3 / 6 observed monthly medians
        #
        # These are historical observations only.
        # --------------------------------------------------------

        last3 = g.tail(3)
        last6 = g.tail(6)

        roll_3m = last3["median"].median()
        roll_6m = last6["median"].median()

        # --------------------------------------------------------
        # Momentum
        # --------------------------------------------------------

        if (
            pd.notna(roll_6m)
            and roll_6m > 0
            and pd.notna(roll_3m)
        ):
            momentum = (
                roll_3m / roll_6m
            ) - 1.0
        else:
            momentum = 0.0

        # --------------------------------------------------------
        # 6-month log-price slope
        #
        # Use actual elapsed months rather than assuming that
        # consecutive observations are one month apart.
        # --------------------------------------------------------

        if len(last6) >= 3:

            x = (
                (
                    last6["sale_month"]
                    - last6["sale_month"].iloc[0]
                )
                .dt.days
                / 30.44
            ).to_numpy()

            y = last6["log_med"].to_numpy()

            # Need at least two distinct time points.
            if (
                len(np.unique(x)) >= 2
                and np.isfinite(x).all()
                and np.isfinite(y).all()
            ):
                slope = np.polyfit(
                    x,
                    y,
                    1,
                )[0]
            else:
                slope = 0.0

        else:
            slope = 0.0

        # --------------------------------------------------------
        # Store result
        # --------------------------------------------------------

        if not isinstance(key, tuple):
            key = (key,)

        row = dict(
            zip(keys, key)
        )

        row.update(
            seg_prev_month_median=latest_median,
            seg_roll_3m_median=roll_3m,
            seg_roll_6m_median=roll_6m,
            seg_momentum_3m=momentum,
            seg_slope_6m=slope,
        )

        rows.append(row)

    # ============================================================
    # 4. Return
    # ============================================================

    result = pd.DataFrame(rows)

    if result.empty:
        return pd.DataFrame(
            columns=keys + [
                "seg_prev_month_median",
                "seg_roll_3m_median",
                "seg_roll_6m_median",
                "seg_momentum_3m",
                "seg_slope_6m",
            ]
        )

    return result


# In[27]:


def build_forecast_rows(
    base_df,
    target_date=FORECAST_MONTH,
    target_gens=TARGET_GENERATIONS,
):
    """
    Build one synthetic forecast row per:

        generation × storage_gb × grade × customer_type

    for the requested forecast month.

    All target-derived / historical market features are constructed using
    information available through LAST_DATA_MONTH only.

    This function does NOT use October prices because those are the quantities
    we are trying to forecast.
    """

    # ================================================================
    # 1. Point-in-time cutoff
    # ================================================================

    as_of = (
        LAST_DATA_MONTH
        .to_period("M")
        .to_timestamp()
    )

    target_date = pd.Timestamp(target_date)

    scope = base_df[
        base_df["generation"].isin(target_gens)
        & (base_df["sale_month"] <= as_of)
    ].copy()

    if scope.empty:
        raise ValueError(
            f"No historical data available through {as_of.date()} "
            f"for generations {target_gens}."
        )

    # ================================================================
    # 2. Historical segment statistics
    # ================================================================

    latest_seg = latest_segment_stats(
        scope,
        as_of_month=as_of,
        keys=SEG_KEYS,
    )

    # Convert to a lookup for fast access.
    if latest_seg.empty:
        latest_seg = pd.DataFrame(columns=SEG_KEYS + [
            "seg_prev_month_median",
            "seg_roll_3m_median",
            "seg_roll_6m_median",
            "seg_momentum_3m",
            "seg_slope_6m",
        ])

    # ================================================================
    # 3. Historical fallback statistics
    #
    # All statistics are calculated only from data <= as_of.
    # ================================================================

    def median_lookup(keys):
        return (
            scope.groupby(keys, observed=True)["total_price"]
            .median()
            .to_dict()
        )

    exact_lookup = median_lookup(SEG_KEYS)

    gen_grade_customer_lookup = median_lookup(
        ["generation", "grade_ord", "customer_type"]
    )

    gen_grade_lookup = median_lookup(
        ["generation", "grade_ord"]
    )

    generation_lookup = median_lookup(
        ["generation"]
    )

    global_median = scope["total_price"].median()

    # ================================================================
    # 4. Generation-level static values
    #
    # These are descriptive/product attributes, not target statistics.
    # They are estimated from historical data available through August.
    # ================================================================

    release_map = (
        scope.groupby("generation")["release_date"]
        .min()
        .to_dict()
    )

    launch_map = (
        scope.groupby("generation")["launch_price"]
        .median()
        .to_dict()
    )

    # For categorical variables, use the most common historical value
    # within generation. These are only used because the forecast rows
    # themselves do not specify a country/color.
    def safe_mode(series, default):
        mode = series.dropna().mode()
        return mode.iloc[0] if not mode.empty else default

    country_mode = (
        scope.groupby("generation")["sale_country"]
        .agg(lambda s: safe_mode(s, "UNKNOWN"))
        .to_dict()
    )

    color_mode = (
        scope.groupby("generation")["color"]
        .agg(lambda s: safe_mode(s, "UNKNOWN"))
        .to_dict()
    )

    # ================================================================
    # 5. Forecast combinations
    # ================================================================

    combos = (
        scope[
            ["generation", "storage_gb"]
        ]
        .drop_duplicates()
        .sort_values(
            ["generation", "storage_gb"]
        )
    )

    GRADE_ORDER = {
        "Grade A": 0,
        "Grade B": 1,
        "Grade C": 2,
    }

    rows = []

    # ================================================================
    # 6. Construct synthetic October rows
    # ================================================================

    for _, c in combos.iterrows():

        generation = c["generation"]
        storage_gb = c["storage_gb"]

        if generation not in release_map:
            continue

        release_date = pd.Timestamp(
            release_map[generation]
        )

        launch_price = launch_map[generation]

        # October product age.
        age_months = (
            (target_date - release_date).days / 30.44
        )

        # Calendar / trend index.
        ym_idx = (
            (target_date.year - MIN_DATE.year) * 12
            + (target_date.month - MIN_DATE.month)
        )

        for grade_label, grade_ord in GRADE_ORDER.items():

            for customer_type in ["B2B", "B2C"]:

                # ----------------------------------------------------
                # Segment key
                # ----------------------------------------------------

                segment_key = (
                    generation,
                    storage_gb,
                    grade_ord,
                    customer_type,
                )

                # ----------------------------------------------------
                # Find latest segment dynamics.
                # ----------------------------------------------------

                seg_match = latest_seg

                for key, value in zip(
                    SEG_KEYS,
                    segment_key,
                ):
                    seg_match = seg_match[
                        seg_match[key] == value
                    ]

                if not seg_match.empty:

                    seg = seg_match.iloc[0]

                    seg_prev = seg["seg_prev_month_median"]
                    seg_roll_3 = seg["seg_roll_3m_median"]
                    seg_roll_6 = seg["seg_roll_6m_median"]
                    seg_momentum = seg["seg_momentum_3m"]
                    seg_slope = seg["seg_slope_6m"]

                else:
                    # ------------------------------------------------
                    # Hierarchical fallback
                    #
                    # 1. exact segment
                    # 2. generation + grade + customer
                    # 3. generation + grade
                    # 4. generation
                    # 5. global
                    # ------------------------------------------------

                    fallback_value = exact_lookup.get(
                        segment_key,
                        np.nan,
                    )

                    if pd.isna(fallback_value):
                        fallback_value = (
                            gen_grade_customer_lookup.get(
                                (
                                    generation,
                                    grade_ord,
                                    customer_type,
                                ),
                                np.nan,
                            )
                        )

                    if pd.isna(fallback_value):
                        fallback_value = (
                            gen_grade_lookup.get(
                                (
                                    generation,
                                    grade_ord,
                                ),
                                np.nan,
                            )
                        )

                    if pd.isna(fallback_value):
                        fallback_value = (
                            generation_lookup.get(
                                generation,
                                np.nan,
                            )
                        )

                    if pd.isna(fallback_value):
                        fallback_value = global_median

                    # No reliable segment-specific trend exists,
                    # therefore use the historical level but do not
                    # invent a trend.
                    seg_prev = fallback_value
                    seg_roll_3 = fallback_value
                    seg_roll_6 = fallback_value
                    seg_momentum = 0.0
                    seg_slope = 0.0

                # ----------------------------------------------------
                # Construct row
                # ----------------------------------------------------

                rows.append(
                    dict(
                        generation=generation,
                        storage_gb=storage_gb,
                        grade_ord=grade_ord,
                        appearance=grade_label,
                        customer_type=customer_type,

                        # Product / lifecycle features
                        age_months=age_months,
                        log_launch_price=np.log1p(
                            launch_price
                        ),

                        # Time features
                        ym_idx=ym_idx,
                        trend_idx=ym_idx,
                        week=int(
                            target_date.isocalendar().week
                        ),

                        month_sin=np.sin(
                            2 * np.pi * target_date.month / 12
                        ),
                        month_cos=np.cos(
                            2 * np.pi * target_date.month / 12
                        ),

                        dow_sin=np.sin(
                            2 * np.pi * target_date.dayofweek / 7
                        ),
                        dow_cos=np.cos(
                            2 * np.pi * target_date.dayofweek / 7
                        ),

                        # Interaction features
                        gen_grade=f"{generation}_{grade_label}",
                        channel_grade=f"{customer_type}_{grade_label}",
                        gen_storage=f"{generation}_{storage_gb}",
                        gen_customer=f"{generation}_{customer_type}",
                        storage_appearance=f"{storage_gb}_{grade_label}",

                        # Categorical features
                        sale_country=country_mode.get(
                            generation,
                            "UNKNOWN",
                        ),
                        color=color_mode.get(
                            generation,
                            "UNKNOWN",
                        ),

                        # Point-in-time market dynamics
                        seg_prev_month_median=seg_prev,
                        seg_roll_3m_median=seg_roll_3,
                        seg_roll_6m_median=seg_roll_6,
                        seg_momentum_3m=seg_momentum,
                        seg_slope_6m=seg_slope,
                    )
                )

    forecast = pd.DataFrame(rows)

    # ================================================================
    # 7. Final safety checks
    # ================================================================

    if forecast.empty:
        raise ValueError(
            "No forecast rows were generated."
        )

    dynamic_cols = [
        "seg_prev_month_median",
        "seg_roll_3m_median",
        "seg_roll_6m_median",
        "seg_momentum_3m",
        "seg_slope_6m",
    ]

    # Replace numerical infinities.
    forecast[dynamic_cols] = (
        forecast[dynamic_cols]
        .replace([np.inf, -np.inf], np.nan)
    )

    # These should never be missing after the hierarchical fallback.
    remaining_dynamic_na = forecast[dynamic_cols].isna().sum()

    if remaining_dynamic_na.any():
        raise ValueError(
            "Forecast rows still contain missing dynamic features:\n"
            f"{remaining_dynamic_na[remaining_dynamic_na > 0]}"
        )

    # Check that every expected categorical combination exists.
    expected_rows = (
        len(combos)
        * len(GRADE_ORDER)
        * 2
    )

    if len(forecast) != expected_rows:
        print(
            f"Warning: expected approximately {expected_rows} "
            f"forecast rows but generated {len(forecast)}."
        )

    # Final point-in-time assertion.
    # Nothing in this function should use data after August.
    assert scope["sale_month"].max() <= as_of

    print(
        f"Built {len(forecast):,} forecast rows "
        f"for {target_date.strftime('%Y-%m')}."
    )

    print(
        f"Historical information cutoff: "
        f"{as_of.strftime('%Y-%m-%d')}"
    )

    print(
        f"Remaining NaNs in dynamic features: "
        f"{int(forecast[dynamic_cols].isna().sum().sum())}"
    )

    return forecast


# ================================================================
# Build October 2026 forecast rows
# ================================================================

forecast_rows = build_forecast_rows(d)

forecast_rows.head()


# 

# 

# In[28]:


def predict_forecast_rows(forecast_rows):
    """
    For each (gen, grade, customer_type) cell:
      1. Look up the routed model.
      2. Refit it on the full available training history.
      3. Predict the synthetic October rows.
      4. Attach the conformal interval.
      5. Persist the actual fitted production model, where one exists, so it
         can be reloaded later without recomputing the whole notebook. Rule-
         based baselines (NaiveDecay / RecentMedian) have no model object --
         that is expected, and is recorded as such rather than silently
         skipped.

    Returns (forecast_priced, production_models): the priced forecast rows,
    and a dict of {(generation, grade, customer_type): fitted_model_or_None}.
    """
    out_frames = []
    production_models = {}
    for (generation, grade_label, customer_type), grp in forecast_rows.groupby(
            ["generation", "appearance", "customer_type"]):
        model_name = ROUTING_TABLE.get((generation, grade_label, customer_type))
        if model_name is None:
            print(f"  no routed model for Gen {generation}/{grade_label}/{customer_type}, skipping")
            continue
        info = MODEL_REGISTRY[model_name]
        pop_df = build_population({"gens": info["gens"], "grades": info["grades"]},
                                   info["customers"])
        train_full = add_segment_dynamics(pop_df, horizon=FORECAST_HORIZON_MONTHS) \
                        .dropna(subset=info["features"] + ["log_price"])


        sink = {}
        _, pred_log = info["fit_predict_fn"](train_full, grp, info["features"], info["cats"],
                                              model_sink=sink)

        grp = grp.copy()
        grp["point_eur"]    = np.expm1(pred_log)
        grp["routed_model"] = model_name

        lowers, uppers, qs = [], [], []
        for _, row in grp.iterrows():
            try:
                lo, hi, q = predict_interval(generation, row.appearance,
                                              row.customer_type, row.point_eur)
            except KeyError:
                lo = hi = q = np.nan
            lowers.append(lo); uppers.append(hi); qs.append(q)
        grp["lower_eur"]     = lowers
        grp["upper_eur"]     = uppers
        grp["conformal_pct"] = [q * 100 if pd.notna(q) else np.nan for q in qs]
        out_frames.append(grp)

        cell_tag = f"Gen{generation}_{grade_label.replace(' ', '')}_{customer_type}"
        fitted_model = sink.get("model")
        if fitted_model is not None:
            save_model(fitted_model, f"production_{cell_tag}")
            save_json({k: v for k, v in sink.items() if k != "model"},
                      f"production_{cell_tag}_meta", "models")
        production_models[(generation, grade_label, customer_type)] = fitted_model

    return pd.concat(out_frames, ignore_index=True), production_models


forecast_priced, PRODUCTION_MODELS = predict_forecast_rows(forecast_rows)

n_saved_models = sum(1 for m in PRODUCTION_MODELS.values() if m is not None)
n_baseline_cells = len(PRODUCTION_MODELS) - n_saved_models
print(f"Persisted {n_saved_models} fitted production model(s) to artifacts/models/.")
print(f"{n_baseline_cells} routed cell(s) use a rule-based baseline "
      f"(NaiveDecay / RecentMedian) with no model object to save -- expected, not an omission.")

# Add the recent-actual cross-check and review flag
RECENT_WINDOW_START = LAST_DATA_MONTH - pd.DateOffset(months=3)
RECENT_MIN_N        = 20
REVIEW_ABS_DELTA_PCT = 15

recent_stats = (d[(d.sale_date >= RECENT_WINDOW_START) & (d.sale_date <= LAST_DATA_MONTH)
                   & d.generation.isin(TARGET_GENERATIONS)]
                  .groupby(SEG_KEYS).total_price.agg(["size", "median"])
                  .rename(columns={"size": "recent_n", "median": "recent_median_eur"})
                  .reset_index())

forecast_final = forecast_priced.merge(recent_stats, on=SEG_KEYS, how="left")
forecast_final["recent_is_thin"] = forecast_final.recent_n.fillna(0) < RECENT_MIN_N
forecast_final.loc[forecast_final.recent_is_thin, "recent_median_eur"] = np.nan
forecast_final["delta_pct"] = np.where(
    forecast_final.recent_is_thin, np.nan,
    (forecast_final.point_eur - forecast_final.recent_median_eur)
     / forecast_final.recent_median_eur * 100
).round(1)


def _status(row):
    """Flag cells whose routed forecast diverges materially from recent actuals,
    or whose recent data is too thin to cross-check."""
    if row.recent_is_thin:
        return "Thin recent data"
    if pd.notna(row.delta_pct) and abs(row.delta_pct) > REVIEW_ABS_DELTA_PCT:
        return "Review — diverges from recent actuals"
    return "OK"


forecast_final["status"] = forecast_final.apply(_status, axis=1)

# Summary counts
n_review = (forecast_final.status.str.startswith("Review")).sum()
n_thin   = (forecast_final.status == "Thin recent data").sum()
print(f"\n{len(forecast_final)} forecast cells: "
      f"{n_review} flagged for review, {n_thin} on thin recent data, "
      f"{len(forecast_final) - n_review - n_thin} OK.")


# ## 11.1 October forecast table — full 36-cell output
# 
# The pipeline now turns the routing decisions into **production October forecasts**. For each `(generation × grade × customer_type)` cell, it refits the routed model on the full available history, predicts the synthetic October rows, attaches the **80% conformal interval**, and saves the fitted production model where one exists.
# 
# The final output also performs a **recent-actuals cross-check** using Jun–Aug sales:
# 
# - `point_eur` — October point forecast.
# - `lower_eur` / `upper_eur` — conformal 80% prediction interval.
# - `recent_median_eur` — median selling price over the latest 3 months.
# - `delta_pct` — forecast's percentage difference from that recent median.
# - `status` — operational review flag.
# 
# ### What does "flagged" mean?
# 
# There are exactly three statuses:
# 
# | Status | Condition | Meaning |
# |---|---|---|
# | **OK** | Recent data is sufficient and `abs(delta_pct) ≤ 15%` | Forecast is consistent with recent actuals |
# | **Thin recent data** | Fewer than **20** sales in Jun–Aug | Not enough recent observations for a reliable cross-check |
# | **Review — diverges from recent actuals** | `abs(delta_pct) > 15%` | Forecast differs materially from the recent median |
# 
# A **15% divergence is not an error**. It means the model is making a relatively large move compared with recent prices and the cell should be reviewed for possible routing issues, stale features, market movement, or data-quality problems.
# 
# Likewise, **"Thin recent data" does not mean the forecast is wrong**. It means the recent median is too noisy to use as a meaningful validation benchmark, so the pipeline deliberately does not calculate `delta_pct`.
# 
# The flags are therefore **advisory rather than rejection rules**: every row still receives a point forecast and conformal interval. The purpose of `status` is to identify where a human should look before the October prices are released.
# 
# ### Why this final check matters
# 
# The earlier sections answer three different questions:
# 
# | Question | Diagnostic |
# |---|---|
# | Does the model generalise? | Rolling backtest and `overfit_gap_pct` |
# | Is the uncertainty interval calibrated? | Conformal `empirical_wtd` coverage |
# | Does the October forecast look reasonable against the latest market? | Jun–Aug cross-check and `status` |
# 
# This final layer therefore turns the modelling pipeline into an **auditable production forecast**: the system produces the price, quantifies its uncertainty, identifies the model used, and explicitly surfaces forecasts that require human review.
# 

# In[29]:


cols = ["generation", "storage_gb", "appearance", "customer_type",
        "routed_model", "point_eur", "lower_eur", "upper_eur",
        "recent_median_eur", "delta_pct", "status"]
forecast_display = (forecast_final[cols]
                     .sort_values(["customer_type", "generation", "storage_gb", "appearance"])
                     .round(1))
forecast_display

save_df(forecast_display, "15_october_forecast_table_display", "predictions")
save_df(forecast_final, "16_forecast_final_full", "predictions")


# ### 11.2 Interactive B2B chart — forecast vs recent actuals

# In[30]:


b2b_view = forecast_final[forecast_final.customer_type == "B2B"].sort_values(
    ["generation", "storage_gb", "appearance"]).copy()
b2b_view["label"] = b2b_view.apply(
    lambda r: f"G{r.generation} {r.storage_gb}GB {r.appearance.replace('Grade ', '')}", axis=1)

fig = go.Figure()
fig.add_trace(go.Bar(x=b2b_view.label, y=b2b_view.recent_median_eur,
                      name="Recent median (Jun–Aug)", marker_color="#cadcfc"))
fig.add_trace(go.Bar(x=b2b_view.label, y=b2b_view.point_eur,
                      name="October forecast", marker_color="#1e2761",
                      error_y=dict(
                          type="data",
                          array=(b2b_view.upper_eur - b2b_view.point_eur).tolist(),
                          arrayminus=(b2b_view.point_eur - b2b_view.lower_eur).tolist(),
                          color="rgba(0,0,0,0.5)")))
fig.update_layout(barmode="group", height=550,
                  title="October 2026 forecast vs recent actuals (B2B channel)",
                  xaxis_title="", yaxis_title="EUR")
fig.update_xaxes(tickangle=-45)
fig.show()
save_fig(fig, "17_forecast_vs_actual_b2b")


# ### 11.3 Interactive B2C chart

# In[31]:


b2c_view = forecast_final[forecast_final.customer_type == "B2C"].sort_values(
    ["generation", "storage_gb", "appearance"]).copy()
b2c_view["label"] = b2c_view.apply(
    lambda r: f"G{r.generation} {r.storage_gb}GB {r.appearance.replace('Grade ', '')}", axis=1)

fig = go.Figure()
fig.add_trace(go.Bar(x=b2c_view.label, y=b2c_view.recent_median_eur,
                      name="Recent median (Jun–Aug)", marker_color="#cadcfc"))
fig.add_trace(go.Bar(x=b2c_view.label, y=b2c_view.point_eur,
                      name="October forecast", marker_color="#1e2761",
                      error_y=dict(
                          type="data",
                          array=(b2c_view.upper_eur - b2c_view.point_eur).tolist(),
                          arrayminus=(b2c_view.point_eur - b2c_view.lower_eur).tolist(),
                          color="rgba(0,0,0,0.5)")))
fig.update_layout(barmode="group", height=550,
                  title="October 2026 forecast vs recent actuals (B2C channel)",
                  xaxis_title="", yaxis_title="EUR")
fig.update_xaxes(tickangle=-45)
fig.show()
save_fig(fig, "18_forecast_vs_actual_b2c")


# ### 11.4 What the review flags mean
# 
# Any cell marked `Review — diverges from recent actuals` means the routed
# model's October forecast is more than 15% away from what that exact segment
# sold for in Jun–Aug. That's not necessarily a bug — some segments really are
# trending hard. But it is a signal that a human should eyeball that cell
# before publishing a price.
# 
# **Cells marked `Thin recent data`** have fewer than 20 recent transactions in
# that exact segment. Their forecast relies more on the model's generalisation
# than on that segment's own recent history, and should be treated with extra
# caution.

# In[32]:


review_only = forecast_final[forecast_final.status.str.startswith("Review")]
if len(review_only):
    print("Cells flagged for review:")
    print(review_only[["generation", "storage_gb", "appearance", "customer_type",
                        "routed_model", "point_eur", "recent_median_eur", "delta_pct"]]
          .to_string(index=False))
else:
    print("No cells flagged for review.")


# In[ ]:





# ## 12. Task 2 — Should we accept Neptune's offer?
# 
# ### 12.1 The offer
# 
# Neptune has offered **€370,000** for **1,000 Gen 11 128 GB devices** for October delivery:
# 
# | Grade | Qty | Implied unit price |
# |---|---:|---:|
# | Grade A | 100 | €370 |
# | Grade B | 300 | €370 |
# | Grade C | 600 | €370 |
# | **Total** | **1,000** | **€370 avg** |
# 
# The offer is a single number, but the portfolio is three different products. We value it grade by grade.
# 
# ### 12.2 Four-way valuation
# 
# We value the same portfolio **four independent ways**, then compare:
# 
# 1. **Routed-model October forecast** — what our pricing system says each grade is worth in October, using the routing table and the conformal intervals.
# 2. **Recent actual median (Jun–Aug)** — what those exact grades actually sold for over the last three months. No model, no assumption.
# 3. **Naive age-decay continuation** — take the recent median and extend it forward by the segment's own historical log-slope. A model-free cross-check that does **not** depend on which model the router picked.
# 4. **Cost basis** — what we paid. The floor below which any deal destroys value.
# 
# Four numbers, one offer. The disagreement between them is the information.
# 
# > **Why four and not one?** No single reference is authoritative. The routed model is our best estimate but carries model risk; the recent median is ground truth but lags; the naive decay is robust but ignores grade mix; cost is a constraint, not a valuation. Agreement across all four is confidence. Disagreement is a question to answer before signing.

# 

# In[33]:


neptune_mask = ((forecast_final.generation == NEPTUNE_GENERATION)
                & (forecast_final.storage_gb == NEPTUNE_STORAGE)
                & (forecast_final.customer_type == NEPTUNE_CUSTOMER))
neptune_rows = forecast_final[neptune_mask].set_index("appearance")

# 1) Routed-model valuation
model_total = sum(NEPTUNE_QTY[g] * neptune_rows.loc[g, "point_eur"] for g in NEPTUNE_QTY)
model_lo    = sum(NEPTUNE_QTY[g] * neptune_rows.loc[g, "lower_eur"] for g in NEPTUNE_QTY)
model_hi    = sum(NEPTUNE_QTY[g] * neptune_rows.loc[g, "upper_eur"] for g in NEPTUNE_QTY)

# 2) Recent actual median
recent_g11 = d[(d.generation == NEPTUNE_GENERATION)
               & (d.storage_gb == NEPTUNE_STORAGE)
               & (d.customer_type == NEPTUNE_CUSTOMER)
               & (d.sale_date >= RECENT_WINDOW_START)]
recent_median = recent_g11.groupby("appearance").total_price.median()
recent_total  = sum(NEPTUNE_QTY[g] * recent_median.get(g, np.nan) for g in NEPTUNE_QTY)

# 3) Naive age-decay continuation (model-free)
naive_decay = {}
for grade in NEPTUNE_QTY:
    seg = d[(d.generation == NEPTUNE_GENERATION) & (d.storage_gb == NEPTUNE_STORAGE)
            & (d.customer_type == NEPTUNE_CUSTOMER) & (d.appearance == grade)]
    monthly = (seg.assign(m=(seg.sale_date.dt.year - MIN_DATE.year) * 12
                              + seg.sale_date.dt.month)
                  .groupby("m").total_price.median().sort_index())
    slope = (np.polyfit(monthly.index.values, np.log(monthly.values), 1)[0]
             if len(monthly) >= 4 else 0.0)
    naive_decay[grade] = recent_median.get(grade, np.nan) * np.exp(slope * FORECAST_HORIZON_MONTHS)
naive_total = sum(NEPTUNE_QTY[g] * naive_decay[g] for g in NEPTUNE_QTY)

# 4) Cost basis
cost_mean  = recent_g11.groupby("appearance").total_cost.mean()
cost_total = sum(NEPTUNE_QTY[g] * cost_mean.get(g, np.nan) for g in NEPTUNE_QTY)

summary = pd.DataFrame({
    "per_unit_avg_eur": [model_total / 1000, recent_total / 1000,
                          naive_total / 1000, cost_total / 1000, NEPTUNE_OFFER_EUR / 1000],
    "portfolio_total_eur": [model_total, recent_total, naive_total,
                             cost_total, NEPTUNE_OFFER_EUR],
}, index=["Routed-model October forecast",
          "Recent actual median (Jun–Aug)",
          "Naive age-decay continuation",
          "Cost basis",
          "Neptune's offer"]).round(0)

print("Neptune portfolio — reference values")
print(summary.to_string())
print()
print(f"Conformal interval on routed-model total : EUR {model_lo:,.0f} – EUR {model_hi:,.0f}")
print(f"Offer vs routed-model forecast            : {NEPTUNE_OFFER_EUR/model_total - 1:+.1%}")
print(f"Offer vs recent actual median              : {NEPTUNE_OFFER_EUR/recent_total - 1:+.1%}")
print(f"Offer vs naive age-decay continuation       : {NEPTUNE_OFFER_EUR/naive_total - 1:+.1%}")
print(f"Offer margin over cost                      : {NEPTUNE_OFFER_EUR/cost_total - 1:+.1%}")


# In[34]:


summary_disp = summary.reset_index().rename(columns={"index": "reference"})
fig = px.bar(summary_disp, x="reference", y="portfolio_total_eur",
             color="reference", text="portfolio_total_eur",
             title="Neptune portfolio valuation — four-way comparison")
fig.update_traces(texttemplate="€%{text:,.0f}", textposition="outside")
fig.add_hline(y=NEPTUNE_OFFER_EUR, line_dash="dash", line_color="black",
              annotation_text=f"Offer €{NEPTUNE_OFFER_EUR:,.0f}")
fig.update_layout(height=500, yaxis_title="Portfolio total (EUR)", showlegend=False)
fig.show()
save_fig(fig, "19_neptune_valuation_chart")


# ### 12.3 Which reference should we lean on? This should be djusted after final run
# 
# §11 flagged two of the three grades as `Review — diverges from recent actuals`. For those, the routed model's October number disagrees with Jun–Aug actuals by more than the 15% review threshold. That does not make the model wrong — Gen 11 prices genuinely fall fast — but it does mean the model's claim is **unverified**.
# 
# The rule: **trust the model only where it has not been flagged.**
# 
# | Grade | §11 route status | Reference used | Why |
# |---|---|---|---|
# | **A** | Review — diverges | Recent actual median | Model claim >15% away from recent actuals |
# | **B** | Review — diverges | Recent actual median | Model claim >15% away from recent actuals |
# | **C** | OK | Routed model | Model and recent actuals agree |
# 
# The result is the **review-adjusted fair value**: flagged grades priced off ground truth, unflagged grades priced off the model. This is the number the recommendation engine treats as *what the portfolio is worth*.
# 
# > **This is a deliberate conservatism.** We are not discarding the model — it still routes, still produces intervals, still wins where it is validated. We are only refusing to let it set the price on grades where its output has not been corroborated by actual sales. When in doubt, ground truth wins.

# 

# In[35]:


cell_status = {g: neptune_rows.loc[g, "status"] for g in NEPTUNE_QTY}
print("Review status per grade (from §11):", cell_status)

review_adjusted_rows = []
for grade in ["Grade A", "Grade B", "Grade C"]:
    status = cell_status.get(grade, "OK")
    if status.startswith("Review"):
        price  = recent_median.get(grade, np.nan)
        source = "Recent actual median (fallback — flagged)"
    else:
        price  = neptune_rows.loc[grade, "point_eur"]
        source = "Routed model (OK)"
    review_adjusted_rows.append({
        "grade": grade, "qty": NEPTUNE_QTY[grade],
        "price_used_eur": round(price, 2),
        "source": source,
        "subtotal_eur": round(price * NEPTUNE_QTY[grade], 0),
    })

review_adjusted = pd.DataFrame(review_adjusted_rows)
fair_value = review_adjusted.subtotal_eur.sum()

print("\nReview-adjusted fair value per grade:")
print(review_adjusted.to_string(index=False))
print()
print(f"Review-adjusted fair value  : EUR {fair_value:,.0f}")
print(f"Neptune's offer             : EUR {NEPTUNE_OFFER_EUR:,.0f}  "
      f"({NEPTUNE_OFFER_EUR/fair_value - 1:+.1%})")

save_df(review_adjusted, "20_neptune_review_adjusted", "tables")
save_json({
    "model_total_eur": float(model_total), "model_lo_eur": float(model_lo),
    "model_hi_eur": float(model_hi), "recent_total_eur": float(recent_total),
    "naive_total_eur": float(naive_total), "cost_total_eur": float(cost_total),
    "fair_value_eur": float(fair_value), "offer_eur": float(NEPTUNE_OFFER_EUR),
}, "21_neptune_summary", "tables")


# ### 12.4 Auto-generated recommendation
# 
# The recommendation below is **derived, not written**. Every threshold lives in `RecommendationConfig`; change one input (model forecast, recent actuals, cost, offer, flag status) and the decision, counter range, floor, and rationale all update automatically. Nothing is hard-coded into the prose.
# 
# #### The policy object
# 
# All business-owned knobs sit in one dataclass so they can be reviewed, diffed, and overridden in one place:
# 
# | Field | Default | Meaning |
# |---|---:|---|
# | `use_model_for_ok_cells` | `True` | If `False`, price every grade off recent actuals — disables the model entirely |
# | `respect_review_flags` | `True` | If `False`, ignore §11 flags and use the model everywhere |
# | `counter_low_mult` | `0.99` | Lower bound of the counter band, as a multiple of fair value |
# | `counter_high_mult` | `1.02` | Upper bound of the counter band |
# | `floor_cost_mult` | `1.10` | Floor cannot be below 110% of cost basis |
# | `floor_recent_mult` | `0.97` | Floor cannot be below 97% of recent actuals |
# | `floor_anchor_mult` | `0.95` | Floor cannot be below 95% of fair value |
# | `accept_mult` | `1.00` | Offer ≥ fair value × this → ACCEPT |
# | `cost_safety_mult` | `1.05` | Offer < cost × this → REJECT outright |
# | `quantum_eur` | `1_000` | Rounding quantum for display |
# 
# #### The decision ladder
# 
# Four outcomes, tried in order:
# 
# | Decision | Condition | Reading |
# |---|---|---|
# | **ACCEPT** | `offer ≥ fair × 1.00` | Offer clears fair value. Take it. |
# | **COUNTER** | `offer ≥ floor` | Below fair value but above the floor. Push back to the counter band. |
# | **CONDITIONAL** | `offer ≥ cost × 1.05` | Below the floor, above cost + margin. Reject unless a strategic reason applies. |
# | **REJECT** | otherwise | Below cost + safety margin. Walk away. |
# 
# #### The floor is the max of three constraints
# ```
# floor = max(
# cost_basis × 1.10, # never sell below 110% of cost
# recent_total × 0.97, # never sell below 97% of recent actuals
# fair_value × 0.95, # never sell below 95% of fair value
# )
# ```
# 
# 
# The **binding** constraint is the one that produced the max — reported alongside the floor so the reader knows *why* the floor is where it is. A floor driven by `cost_basis` says "we cannot afford to go lower"; a floor driven by `fair_value` says "the market will not bear lower."
# 
# #### Why the engine, not a paragraph
# 
# A written recommendation goes stale the moment any input changes. An engine that consumes the same inputs the rest of the notebook produces cannot drift from them — the prose and the numbers are the same artefact. Every run re-derives the verdict from the current state of the data.
# 
# 

# In[36]:


# The recommendation below is fully derived from the valuation table. Change
# any input (model forecast, recent actuals, cost, offer, flag status) and the
# decision, counter range, floor, and rationale all update automatically.
# Every tunable lives in `RecommendationConfig`.

# %%
from dataclasses import dataclass, asdict, field
from typing import Optional, List, Dict
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Tunable policy — every threshold the business owns is here
# ---------------------------------------------------------------------------
@dataclass
class RecommendationConfig:
    # --- how to build the fair value ---
    use_model_for_ok_cells: bool = True     # if False, always use recent_median
    respect_review_flags:   bool = True     # if False, ignore flags entirely

    # --- counter band (multiples of fair value) ---
    counter_low_mult:  float = 0.99
    counter_high_mult: float = 1.02

    # --- floor = max of three constraints ---
    floor_cost_mult:   float = 1.10         # >= 110 % of cost basis
    floor_recent_mult: float = 0.97         # >=  97 % of recent median
    floor_anchor_mult: float = 0.95         # >=  95 % of fair value

    # --- decision thresholds ---
    accept_mult:       float = 1.00         # offer >= fair * 1.00  -> ACCEPT
    cost_safety_mult:  float = 1.05         # offer <  cost * 1.05  -> REJECT

    # --- rounding for display ---
    round_to_eur:      int   = 1_000


# ---------------------------------------------------------------------------
# Core engine
# ---------------------------------------------------------------------------
def generate_recommendation(
    *,
    offer_eur: float,
    per_grade: pd.DataFrame,          # cols: grade, qty, model_point_eur,
                                      #       recent_median_eur, status
    cost_total_eur: float,
    conformal_lo_eur: Optional[float] = None,
    conformal_hi_eur: Optional[float] = None,
    cfg: Optional[RecommendationConfig] = None,
) -> Dict:
    """Return a fully-derived recommendation for a B2B portfolio offer.

    Decision rules (all thresholds are configurable via `cfg`):
      ACCEPT       : offer >= fair_value * accept_mult
      COUNTER      : offer >= floor
      CONDITIONAL  : offer >= cost_total * cost_safety_mult  (accept only with
                     a documented strategic reason)
      REJECT       : otherwise
    """
    cfg = cfg or RecommendationConfig()
    rnd = cfg.round_to_eur

    # --- 1. Per-grade reference price -----------------------------------------
    rows = []
    for _, r in per_grade.iterrows():
        flagged = str(r["status"]).lower().startswith("review")

        if cfg.respect_review_flags and flagged:
            price, src = r["recent_median_eur"], "recent actual (flagged → fallback)"
        elif cfg.use_model_for_ok_cells:
            price, src = r["model_point_eur"], "routed model (OK)"
        else:
            price, src = r["recent_median_eur"], "recent actual"

        rows.append({
            "grade":          r["grade"],
            "qty":            int(r["qty"]),
            "status":         r["status"],
            "price_used_eur": float(price),
            "source":         src,
            "subtotal_eur":   float(price) * int(r["qty"]),
        })
    per_grade_out = pd.DataFrame(rows)

    # --- 2. Portfolio totals --------------------------------------------------
    fair_value   = per_grade_out.subtotal_eur.sum()
    recent_total = (per_grade.recent_median_eur * per_grade.qty).sum()
    model_total  = (per_grade.model_point_eur  * per_grade.qty).sum()

    # --- 3. Counter band ------------------------------------------------------
    counter_low  = fair_value * cfg.counter_low_mult
    counter_high = fair_value * cfg.counter_high_mult

    # --- 4. Floor = max of three constraints ----------------------------------
    floor_candidates = {
        "cost_basis":   cost_total_eur * cfg.floor_cost_mult,
        "recent_median": recent_total * cfg.floor_recent_mult,
        "fair_value":    fair_value * cfg.floor_anchor_mult,
    }
    floor_eur      = max(floor_candidates.values())
    floor_binding  = max(floor_candidates, key=floor_candidates.get)

    # --- 5. Decision ----------------------------------------------------------
    if offer_eur >= fair_value * cfg.accept_mult:
        decision = "ACCEPT"
    elif offer_eur >= floor_eur:
        decision = "COUNTER"
    elif offer_eur >= cost_total_eur * cfg.cost_safety_mult:
        decision = "CONDITIONAL"
    else:
        decision = "REJECT"

    # --- 6. Rationale & conditions --------------------------------------------
    gap_eur = fair_value - offer_eur
    gap_pct = (offer_eur / fair_value - 1) * 100

    flagged_grades = per_grade_out.loc[
        per_grade_out.status.str.lower().str.startswith("review"), "grade"
    ].tolist()

    rationale_bits = []
    rationale_bits.append(
        f"Offer €{offer_eur:,.0f} vs fair value €{fair_value:,.0f} "
        f"({gap_pct:+.1f}%, €{gap_eur:,.0f} on the table)."
    )
    rationale_bits.append(
        f"Floor €{floor_eur:,.0f} (binding constraint: {floor_binding})."
    )
    if flagged_grades:
        rationale_bits.append(
            f"Grades {', '.join(flagged_grades)} flagged → priced off recent actuals."
        )
    rationale = " ".join(rationale_bits)

    conditions: List[str] = []
    if decision in ("CONDITIONAL", "REJECT"):
        conditions = [
            "Neptune commits to a repeat-volume pipeline (Q4+).",
            "There is a documented inventory / cash reason to clear before year-end.",
            "We explicitly want to transfer Gen 11 price-decline risk.",
        ]

    # --- 7. Action text -------------------------------------------------------
    if decision == "ACCEPT":
        action = (f"Accept. Offer clears fair value by "
                  f"€{offer_eur - fair_value:,.0f}.")
    elif decision == "COUNTER":
        action = (f"Counter at €{round(counter_low, -3):,.0f}–"
                  f"€{round(counter_high, -3):,.0f}. "
                  f"Accept no lower than €{round(floor_eur, -3):,.0f}.")
    elif decision == "CONDITIONAL":
        action = (f"Reject unless a strategic condition holds. "
                  f"Minimum defensible price: €{round(floor_eur, -3):,.0f}. "
                  f"Counter at €{round(counter_low, -3):,.0f}–"
                  f"€{round(counter_high, -3):,.0f}.")
    else:
        action = (f"Reject. Offer is below the cost-safety line "
                  f"(€{cost_total_eur * cfg.cost_safety_mult:,.0f}).")

    return {
        # inputs (echoed back for audit)
        "offer_eur":        round(offer_eur, rnd),
        "cost_total_eur":   round(cost_total_eur, rnd),
        "model_total_eur":  round(model_total, rnd),
        "recent_total_eur": round(recent_total, rnd),
        "conformal_lo_eur": None if conformal_lo_eur is None else round(conformal_lo_eur, rnd),
        "conformal_hi_eur": None if conformal_hi_eur is None else round(conformal_hi_eur, rnd),
        # derived
        "fair_value_eur":   round(fair_value, rnd),
        "counter_low_eur":  round(counter_low, rnd),
        "counter_high_eur": round(counter_high, rnd),
        "floor_eur":        round(floor_eur, rnd),
        "floor_binding":    floor_binding,
        "floor_candidates": {k: round(v, rnd) for k, v in floor_candidates.items()},
        # verdict
        "decision":         decision,
        "gap_eur":          round(gap_eur, rnd),
        "gap_pct":          round(gap_pct, 1),
        "flagged_grades":   flagged_grades,
        "rationale":        rationale,
        "conditions":       conditions,
        "action":           action,
        # per-grade detail
        "per_grade":        per_grade_out.to_dict(orient="records"),
        "config":           asdict(cfg),
    }


# ---------------------------------------------------------------------------
# Markdown renderer — turns the dict into the §12.4 prose
# ---------------------------------------------------------------------------
def render_recommendation(rec: Dict) -> str:
    d = rec["decision"]
    lines = []
    lines.append(f"### 12.4 Recommendation — **{d}**\n")
    lines.append(f"**{rec['action']}**\n")
    lines.append(f"- Fair value (review-adjusted): **€{rec['fair_value_eur']:,}**")
    lines.append(f"- Counter range: **€{rec['counter_low_eur']:,} – "
                 f"€{rec['counter_high_eur']:,}**")
    lines.append(f"- Floor: **€{rec['floor_eur']:,}** "
                 f"(binding: {rec['floor_binding']})")
    lines.append(f"- Offer vs fair value: **{rec['gap_pct']:+.1f}%** "
                 f"(€{rec['gap_eur']:,} on the table)")
    if rec.get("conformal_lo_eur"):
        lines.append(f"- Conformal 80% interval on routed total: "
                     f"€{rec['conformal_lo_eur']:,} – €{rec['conformal_hi_eur']:,}")
    if rec["flagged_grades"]:
        lines.append(f"- Flagged grades (priced off recent actuals): "
                     f"**{', '.join(rec['flagged_grades'])}**")
    lines.append("")
    lines.append("**Per-grade valuation used**\n")
    lines.append("| Grade | Qty | Price used (€) | Source | Subtotal (€) |")
    lines.append("|---|---:|---:|---|---:|")
    for r in rec["per_grade"]:
        lines.append(f"| {r['grade']} | {r['qty']} | {r['price_used_eur']:.2f} "
                     f"| {r['source']} | {r['subtotal_eur']:,.0f} |")
    lines.append("")
    if rec["conditions"]:
        lines.append("**Accept below floor only if one of:**\n")
        for c in rec["conditions"]:
            lines.append(f"- {c}")
        lines.append("")
    lines.append(f"*{rec['rationale']}*")
    return "\n".join(lines)


# In[37]:


# %% Build the input frame from the notebook's existing variables
per_grade = pd.DataFrame({
    "grade":             ["Grade A", "Grade B", "Grade C"],
    "qty":               [NEPTUNE_QTY["Grade A"],
                          NEPTUNE_QTY["Grade B"],
                          NEPTUNE_QTY["Grade C"]],
    "model_point_eur":   [neptune_rows.loc["Grade A", "point_eur"],
                          neptune_rows.loc["Grade B", "point_eur"],
                          neptune_rows.loc["Grade C", "point_eur"]],
    "recent_median_eur": [recent_median.get("Grade A", np.nan),
                          recent_median.get("Grade B", np.nan),
                          recent_median.get("Grade C", np.nan)],
    "status":            [cell_status.get("Grade A", "OK"),
                          cell_status.get("Grade B", "OK"),
                          cell_status.get("Grade C", "OK")],
})

rec = generate_recommendation(
    offer_eur        = NEPTUNE_OFFER_EUR,
    per_grade        = per_grade,
    cost_total_eur   = cost_total,
    conformal_lo_eur = model_lo,
    conformal_hi_eur = model_hi,
    cfg              = RecommendationConfig(),   # defaults
)

# Print headline
print("=" * 72)
print(f"DECISION     : {rec['decision']}")
print(f"FAIR VALUE   : €{rec['fair_value_eur']:,}")
print(f"COUNTER      : €{rec['counter_low_eur']:,} – €{rec['counter_high_eur']:,}")
print(f"FLOOR        : €{rec['floor_eur']:,}  (binding: {rec['floor_binding']})")
print(f"OFFER vs FV  : {rec['gap_pct']:+.1f}%  (€{rec['gap_eur']:,})")
print(f"FLAGGED      : {rec['flagged_grades']}")
print("=" * 72)

# Print generated §12.4
print(render_recommendation(rec))

# Persist alongside the other artifacts
save_json(rec, "22_neptune_recommendation", "tables")


# #### Input resolution — dynamic with static fallback
# 
# The engine needs six inputs: `offer_eur`, `cost_total_eur`, `per_grade`, and optionally `conformal_lo_eur` / `conformal_hi_eur`. In a live notebook these all exist as variables from §12.2 and §12.3. In a fresh kernel — or when the section is run standalone — they may not.
# 
# The resolution layer handles both cases:
# 
# ```python
# def _get(name, fallback=None):
#     v = globals().get(name, None)
#     if v is None or pd.isna(v):
#         return fallback
#     return v
# ```
# 
# - **If the notebook variable exists and is finite** → use it. The engine runs on the live data.
# - **If it is missing or NaN** → fall back to the static §12 values hard-coded alongside.
# 
# The `_extraction_source` flag prints `DYNAMIC (from notebook)` or `STATIC (fallback)` at the top of the output, so there is never any ambiguity about which path ran. Silent fallbacks are how stale numbers survive into decks; this one announces itself.
# 
# #### The `_q()` quantum-rounding fix
# 
# Earlier drafts used `round(x, 1000)` — a bug. `round`'s second argument is **decimal places**, not a step size, so `round(x, 1000)` is a no-op for any normal float and `round(x, -3)` would be the correct call for "nearest thousand."
# 
# `_q()` does it explicitly and safely:
# 
# ```python
# def _q(x, quantum=1_000):
#     if x is None: return None
#     x = float(x)
#     if not np.isfinite(x): return None
#     return float(round(x / quantum) * quantum)
# ```
# 
# Divide by the quantum, round to the nearest integer, multiply back. Works for any quantum, returns `None` for NaN/inf rather than propagating a corrupt number, and is used everywhere the output is displayed so every euro figure in the rendered recommendation is on the same 1,000-euro grid.
# 
# #### Per-grade assembly
# 
# The engine takes a `per_grade` frame with exactly five columns: `grade`, `qty`, `model_point_eur`, `recent_median_eur`, `status`. Two sources feed it:
# 
# - **Dynamic** — assembled from `neptune_rows`, `recent_median`, `cell_status`, and `NEPTUNE_QTY` if all four exist in the notebook namespace.
# - **Static** — the §12 figures verbatim, used only if the dynamic assembly fails.
# 
# The engine asserts on the frame's schema before running. A missing column fails loudly with a clear message, not silently with a wrong number.
# 
# #### What gets persisted
# 
# `save_json(rec, "22_neptune_recommendation", "tables")` writes the **entire recommendation dict** — every input echoed back, every derived number, the binding floor constraint, the per-grade table, the config that produced it. The deck, the memo, and the negotiation script all cite the same JSON. If any of them disagrees with it, one of them is wrong.

# 
# #### The rendered recommendation
# 
# `render_recommendation(rec)` turns the dict into the markdown that appears in the final report. It emits, in order:
# 
# 1. **Verdict and action line** — the decision, and the one-sentence instruction.
# 2. **Key figures** — fair value, counter range, floor (with binding constraint), offer gap, conformal interval.
# 3. **Flagged grades** — which grades were priced off recent actuals because §11 flagged them.
# 4. **Per-grade valuation table** — every grade's qty, price used, source of that price, and subtotal.
# 5. **Conditions** — only if the decision is CONDITIONAL or REJECT, the three strategic reasons that would justify accepting below floor.
# 6. **Rationale** — the one-paragraph audit trail: offer vs fair value, floor and its binding constraint, flagged grades.
# 
# Every number in the output comes from `rec`, and every field in `rec` comes from the engine's inputs. Change the offer, the cost, the flags, or the config — the rendered prose changes with them. There is no second place where a number lives.

# In[38]:


# =============================================================================
# Skytek × Neptune — Recommendation engine
#   • Extracts every number dynamically from the notebook when available
#   • Falls back to the static §12 numbers otherwise
#   • Fixes the round(x, 1000) → NaN bug via the _q() helper
# =============================================================================
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 0. Quantum-rounding helper (round to nearest €N, not to N decimals)
# ---------------------------------------------------------------------------
def _q(x, quantum=1_000):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(x):
        return None
    return float(round(x / quantum) * quantum)


# ---------------------------------------------------------------------------
# 1. Policy
# ---------------------------------------------------------------------------
@dataclass
class RecommendationConfig:
    use_model_for_ok_cells: bool  = True
    respect_review_flags:   bool  = True
    counter_low_mult:       float = 0.99
    counter_high_mult:      float = 1.02
    floor_cost_mult:        float = 1.10
    floor_recent_mult:      float = 0.97
    floor_anchor_mult:      float = 0.95
    accept_mult:            float = 1.00
    cost_safety_mult:       float = 1.05
    quantum_eur:            int   = 1_000


# ---------------------------------------------------------------------------
# 2. Engine
# ---------------------------------------------------------------------------
def generate_recommendation(
    *,
    offer_eur: float,
    per_grade: pd.DataFrame,
    cost_total_eur: float,
    conformal_lo_eur: Optional[float] = None,
    conformal_hi_eur: Optional[float] = None,
    cfg: Optional[RecommendationConfig] = None,
) -> Dict:
    cfg = cfg or RecommendationConfig()
    q = cfg.quantum_eur

    # --- guards: fail loudly on missing critical inputs --------------------
    assert pd.notna(offer_eur),      "offer_eur is NaN"
    assert pd.notna(cost_total_eur), "cost_total_eur is NaN"
    assert {"grade", "qty", "model_point_eur", "recent_median_eur", "status"} \
           .issubset(per_grade.columns), "per_grade missing required columns"
    assert (per_grade["qty"] > 0).all(), "per_grade has non-positive qty"

    # --- per-grade reference price -----------------------------------------
    rows = []
    for _, r in per_grade.iterrows():
        flagged = str(r["status"]).lower().startswith("review")
        if cfg.respect_review_flags and flagged:
            price = r["recent_median_eur"]
            src   = "recent actual (flagged → fallback)"
        elif cfg.use_model_for_ok_cells:
            price = r["model_point_eur"]
            src   = "routed model (OK)"
        else:
            price = r["recent_median_eur"]
            src   = "recent actual"
        rows.append({
            "grade":          r["grade"],
            "qty":            int(r["qty"]),
            "status":         r["status"],
            "price_used_eur": float(price),
            "source":         src,
            "subtotal_eur":   float(price) * int(r["qty"]),
        })
    per_grade_out = pd.DataFrame(rows)

    fair_value   = float(per_grade_out.subtotal_eur.sum())
    recent_total = float((per_grade.recent_median_eur * per_grade.qty).sum())
    model_total  = float((per_grade.model_point_eur  * per_grade.qty).sum())

    counter_low  = fair_value * cfg.counter_low_mult
    counter_high = fair_value * cfg.counter_high_mult

    floor_candidates = {
        "cost_basis":    cost_total_eur * cfg.floor_cost_mult,
        "recent_median": recent_total   * cfg.floor_recent_mult,
        "fair_value":    fair_value     * cfg.floor_anchor_mult,
    }
    floor_eur     = float(max(floor_candidates.values()))
    floor_binding = max(floor_candidates, key=floor_candidates.get)

    if offer_eur >= fair_value * cfg.accept_mult:
        decision = "ACCEPT"
    elif offer_eur >= floor_eur:
        decision = "COUNTER"
    elif offer_eur >= cost_total_eur * cfg.cost_safety_mult:
        decision = "CONDITIONAL"
    else:
        decision = "REJECT"

    gap_eur = fair_value - offer_eur
    gap_pct = (offer_eur / fair_value - 1) * 100

    flagged_grades = per_grade_out.loc[
        per_grade_out.status.str.lower().str.startswith("review"), "grade"
    ].tolist()

    rationale = (
        f"Offer €{offer_eur:,.0f} vs fair value €{fair_value:,.0f} "
        f"({gap_pct:+.1f}%, €{gap_eur:,.0f} on the table). "
        f"Floor €{floor_eur:,.0f} (binding constraint: {floor_binding})."
        + (f" Grades {', '.join(flagged_grades)} flagged → priced off recent actuals."
           if flagged_grades else "")
    )

    conditions = []
    if decision in ("CONDITIONAL", "REJECT"):
        conditions = [
            "Neptune commits to a repeat-volume pipeline (Q4+).",
            "There is a documented inventory / cash reason to clear before year-end.",
            "We explicitly want to transfer Gen 11 price-decline risk.",
        ]

    if decision == "ACCEPT":
        action = f"Accept. Offer clears fair value by €{offer_eur - fair_value:,.0f}."
    elif decision == "COUNTER":
        action = (f"Counter at €{_q(counter_low, q):,.0f}–€{_q(counter_high, q):,.0f}. "
                  f"Accept no lower than €{_q(floor_eur, q):,.0f}.")
    elif decision == "CONDITIONAL":
        action = (f"Reject unless a strategic condition holds. "
                  f"Minimum defensible price: €{_q(floor_eur, q):,.0f}. "
                  f"Counter at €{_q(counter_low, q):,.0f}–€{_q(counter_high, q):,.0f}.")
    else:
        action = (f"Reject. Offer is below the cost-safety line "
                  f"(€{_q(cost_total_eur * cfg.cost_safety_mult, q):,.0f}).")

    return {
        "offer_eur":        _q(offer_eur, q),
        "cost_total_eur":   _q(cost_total_eur, q),
        "model_total_eur":  _q(model_total, q),
        "recent_total_eur": _q(recent_total, q),
        "conformal_lo_eur": None if conformal_lo_eur is None else _q(conformal_lo_eur, q),
        "conformal_hi_eur": None if conformal_hi_eur is None else _q(conformal_hi_eur, q),
        "fair_value_eur":   _q(fair_value, q),
        "counter_low_eur":  _q(counter_low, q),
        "counter_high_eur": _q(counter_high, q),
        "floor_eur":        _q(floor_eur, q),
        "floor_binding":    floor_binding,
        "floor_candidates": {k: _q(v, q) for k, v in floor_candidates.items()},
        "decision":         decision,
        "gap_eur":          _q(gap_eur, q),
        "gap_pct":          round(gap_pct, 1),
        "flagged_grades":   flagged_grades,
        "rationale":        rationale,
        "conditions":       conditions,
        "action":           action,
        "per_grade":        per_grade_out.to_dict(orient="records"),
        "config":           asdict(cfg),
    }


# ---------------------------------------------------------------------------
# 3. Renderer
# ---------------------------------------------------------------------------
def render_recommendation(rec: Dict) -> str:
    lines = [f"### 12.4 Recommendation — **{rec['decision']}**\n",
             f"**{rec['action']}**\n",
             f"- Fair value (review-adjusted): **€{rec['fair_value_eur']:,.0f}**",
             f"- Counter range: **€{rec['counter_low_eur']:,.0f} – €{rec['counter_high_eur']:,.0f}**",
             f"- Floor: **€{rec['floor_eur']:,.0f}** (binding: {rec['floor_binding']})",
             f"- Offer vs fair value: **{rec['gap_pct']:+.1f}%** (€{rec['gap_eur']:,.0f} on the table)"]
    if rec.get("conformal_lo_eur"):
        lines.append(f"- Conformal 80% interval: €{rec['conformal_lo_eur']:,.0f} – €{rec['conformal_hi_eur']:,.0f}")
    if rec["flagged_grades"]:
        lines.append(f"- Flagged grades: **{', '.join(rec['flagged_grades'])}**")
    lines.append("")
    lines.append("| Grade | Qty | Price used (€) | Source | Subtotal (€) |")
    lines.append("|---|---:|---:|---|---:|")
    for r in rec["per_grade"]:
        lines.append(f"| {r['grade']} | {r['qty']} | {r['price_used_eur']:.2f} "
                     f"| {r['source']} | {r['subtotal_eur']:,.0f} |")
    if rec["conditions"]:
        lines.append("\n**Accept below floor only if one of:**\n")
        for c in rec["conditions"]:
            lines.append(f"- {c}")
    lines.append(f"\n*{rec['rationale']}*")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Dynamic extraction with static fallback
# ---------------------------------------------------------------------------
_g = globals()   # notebook namespace

def _get(name, fallback=None):
    """Return notebook variable if it exists and is not None/NaN, else fallback."""
    v = _g.get(name, None)
    if v is None:
        return fallback
    try:
        if pd.isna(v):
            return fallback
    except (TypeError, ValueError):
        pass
    return v

# ---- Offer / cost / totals --------------------------------------------------
OFFER_EUR        = _get("NEPTUNE_OFFER_EUR",          370_000)
COST_TOTAL_EUR   = _get("cost_total",                 312_092)
MODEL_TOTAL_EUR  = _get("model_total",                453_377)
RECENT_TOTAL_EUR = _get("recent_total",               392_997)
CONFORMAL_LO_EUR = _get("model_lo",                   408_332)
CONFORMAL_HI_EUR = _get("model_hi",                   498_422)

# ---- Per-grade: prefer notebook objects, fall back to static --------------
def _build_per_grade_dynamic():
    """Try to assemble the per-grade table from notebook variables."""
    try:
        neptune_rows  = _g["neptune_rows"]        # DataFrame indexed by grade
        recent_median = _g["recent_median"]       # Series indexed by grade
        cell_status   = _g["cell_status"]         # dict {grade: status}
        qty_map       = _g["NEPTUNE_QTY"]         # dict {grade: qty}
    except KeyError:
        return None

    rows = []
    for grade in ["Grade A", "Grade B", "Grade C"]:
        if grade not in qty_map:
            return None
        rows.append({
            "grade":             grade,
            "qty":               int(qty_map[grade]),
            "model_point_eur":   float(neptune_rows.loc[grade, "point_eur"]),
            "recent_median_eur": float(recent_median.get(grade, np.nan)),
            "status":            str(cell_status.get(grade, "OK")),
        })
    df = pd.DataFrame(rows)
    if df[["model_point_eur", "recent_median_eur"]].isna().any().any():
        return None
    return df

PER_GRADE_DYN = _build_per_grade_dynamic()

# Static fallback (verbatim from §12)
PER_GRADE_STATIC = pd.DataFrame([
    {"grade": "Grade A", "qty": 100,
     "model_point_eur": 439.76,        # flagged → not used by engine
     "recent_median_eur": 439.76,
     "status": "Review — diverges from recent actuals"},
    {"grade": "Grade B", "qty": 300,
     "model_point_eur": 406.57,        # flagged → not used by engine
     "recent_median_eur": 406.57,
     "status": "Review — diverges from recent actuals"},
    {"grade": "Grade C", "qty": 600,
     "model_point_eur": 415.57,        # OK → used by engine
     "recent_median_eur": 378.42,      # (392,997 − 43,976 − 121,971) / 600
     "status": "OK"},
])

PER_GRADE = PER_GRADE_DYN if PER_GRADE_DYN is not None else PER_GRADE_STATIC
_extraction_source = "DYNAMIC (from notebook)" if PER_GRADE_DYN is not None else "STATIC (fallback)"


# ---------------------------------------------------------------------------
# 5. Run the engine
# ---------------------------------------------------------------------------
rec = generate_recommendation(
    offer_eur        = OFFER_EUR,
    per_grade        = PER_GRADE,
    cost_total_eur   = COST_TOTAL_EUR,
    conformal_lo_eur = CONFORMAL_LO_EUR,
    conformal_hi_eur = CONFORMAL_HI_EUR,
    cfg              = RecommendationConfig(),
)

# --- 5a. Headline ----------------------------------------------------------
print("=" * 72)
print(f"INPUT SOURCE : {_extraction_source}")
print("=" * 72)
print(f"DECISION     : {rec['decision']}")
print(f"FAIR VALUE   : €{rec['fair_value_eur']:,.0f}")
print(f"COUNTER      : €{rec['counter_low_eur']:,.0f} – €{rec['counter_high_eur']:,.0f}")
print(f"FLOOR        : €{rec['floor_eur']:,.0f}  (binding: {rec['floor_binding']})")
print(f"OFFER vs FV  : {rec['gap_pct']:+.1f}%  (€{rec['gap_eur']:,.0f})")
print(f"FLAGGED      : {rec['flagged_grades']}")
print("=" * 72)
print()
print("Floor candidates (before max):")
for k, v in rec["floor_candidates"].items():
    print(f"  {k:<15} €{v:,.0f}")
print()
print(f"Extracted inputs:")
print(f"  Offer      : €{OFFER_EUR:,.0f}")
print(f"  Cost basis : €{COST_TOTAL_EUR:,.0f}")
print(f"  Model total: €{MODEL_TOTAL_EUR:,.0f}")
print(f"  Recent     : €{RECENT_TOTAL_EUR:,.0f}")
print(f"  Conformal  : €{CONFORMAL_LO_EUR:,.0f} – €{CONFORMAL_HI_EUR:,.0f}")
print()

# --- 5b. Generated §12.4 ---------------------------------------------------
print(render_recommendation(rec))


# In[ ]:





# 

# ## 13. Limitations and next steps
# 
# ### 13.1 The objective this notebook actually optimizes — stated explicitly
# 
# Every model in this notebook was trained to minimize **prediction error on
# realized transaction price** (MAE / MAPE on `log(price)`). That is the right
# objective for Task 1 as asked: *"what can we expect to sell these for"* is a
# forecasting question, and the routing + conformal-interval machinery in §6–10
# is built to answer it as reliably as the data allows.
# 
# It is worth being explicit that **this is not the same objective as pricing
# optimization.** A forecast tells you what a device will *likely* sell for at
# whatever price and speed the market has recently produced. It does not tell
# you what price to *list at* to get the best outcome for the business — those
# are different questions, and Task 2 (the Neptune offer) is really a preview
# of the second one: we used the forecast as a **reference point** to judge an
# offer, not as an **optimizer** that chose the offer for us. The rest of this
# section makes that gap, and what closing it would require, concrete.
# 
# ### 13.2 What a genuine pricing-optimization system would add
# 
# A price *forecast* answers "what will this likely sell for." A price
# *optimization* answers "what should we list this at" — and that requires
# modelling how the business outcome changes **as a function of the price we
# choose**, not just what happened at the price we historically charged.
# Concretely, that means adding:
# 
# - **Demand / price-elasticity curves.** How does the probability of a sale
#   (and the speed of it — see `days_in_live`) change as listed price moves up
#   or down from where we've historically priced? Our current data only shows
#   us the price a device *did* sell at, never what would have happened at a
#   different price for the same listing — so elasticity cannot be read off
#   this dataset directly (§13.3 below).
# - **Competitor pricing.** Our price sits inside a market with other
#   recommerce sellers offering comparable generation/grade/storage
#   combinations. Without visibility into what they charge and how often they
#   win the sale, we cannot tell whether a given forecast is a price a rational
#   buyer will actually choose us at, or one that quietly pushes volume to a
#   competitor.
# - **An explicit profit or revenue objective.** Right now, "good" means
#   "close to what similar devices recently sold for." A pricing-optimization
#   objective should instead be something like: choose the listing price that
#   maximizes
#   `expected profit = price × P(sell within target window | price) − cost − holding_cost × E[days_in_live | price]`,
#   explicitly trading a higher price against a lower chance (and slower
#   speed) of sale — rather than reporting a single expected price and leaving
#   that trade-off implicit.
# - **Inventory and cash-flow constraints.** A full optimization would also
#   weigh warehousing cost, working-capital tie-up, and any portfolio-level
#   targets (e.g. clearing Gen 8 stock ahead of a planned wind-down) — none of
#   which this notebook currently sees.
# 
# None of this invalidates Task 1's forecast — it remains the right *input* to
# an optimizer. But it should be presented as one input, not the finished
# pricing decision.
# 
# ### 13.3 What additional data/methods each piece would need
# 
# | Capability | Method | Data we don't currently have |
# |---|---|---|
# | Time-to-sell as a function of price | **Survival analysis** (e.g. Cox proportional hazards or an accelerated-failure-time model) on `days_in_live`, treating unsold listings as censored | The **listed** price at time of listing (we only have the final `total_price` at sale) and any still-unsold listings, which are currently absent from a sales-only table |
# | True causal effect of price on sell-through (elasticity) | **Causal inference** (e.g. instrumental variables, matching, or a difference-in-differences design around known historical price changes) | A source of price variation that isn't itself driven by the outcome — historical prices here were set by pricing specialists using judgment, so naively regressing sales on price will confound "price was low" with "device was already hard to sell," and get the sign of elasticity wrong if left uncorrected |
# | Validated, decision-grade elasticity estimates | **A/B testing** — randomize listing price within a small band across otherwise-similar listings (same generation/grade/storage/region) and measure the effect on conversion and time-to-sell | A live experimentation capability on the listing platform, plus a large enough volume per segment to detect the effect — thinner segments (e.g. Gen 11 B2C) may never support this directly and would need to borrow strength from thicker ones |
# | Competitive positioning | Direct comparison against market price | Competitor listing prices for matched generation/grade/storage combinations, which would need to be sourced externally (scraping, a market-data vendor, or a licensing arrangement) |
# 
# ### 13.4 What this notebook does well, as delivered
# 
# - Evaluates every model at the horizon it will actually be used at (2 months
#   ahead), not the more forgiving 1-month window.
# - Compares four model families across the populations that matter.
# - Routes each (generation × grade × channel) cell to whichever config the
#   backtest evidence supports, biased toward simplicity.
# - Attaches a calibrated, recency-weighted conformal interval to every forecast.
# - Flags any cell whose point forecast disagrees materially with recent actuals.
# 
# ### 13.5 What it does not cover, and should before this runs live monthly
# 
# - **Re-run once September and October actuals land.** This is the single most
#   important sanity check. The routing table and conformal widths should be
#   re-evaluated against real outcomes; if they change materially, that is a
#   finding, not a bug.
# - **Wire the ACI tracker into the monthly close.** Call `update_aci(...)` for
#   every cell as its month closes. Without fresh updates, the interval falls
#   back to the static calibration and may drift from the target coverage.
# - **Human review for thin/flagged cells.** Any cell marked `Thin recent data`
#   or `Review` should get an analyst's sign-off before publication.
# - **`N_TUNING_TRIALS` is modest (20).** A production run with more compute
#   budget could search wider; the routing decision is what matters for the
#   delivered forecast.
# 
# ### 13.6 Recommended sequencing toward full pricing optimization
# 
# 1. **Now — monitor the forecasting system** (§13.5) and use it, as delivered,
#    as a reference price for decisions like Neptune's offer.
# 2. **Next quarter — add the survival-analysis view.** Start capturing listed
#    price (not just sale price) and unsold-listing status; this alone lets us
#    report "expected days to sell" alongside "expected price" for any
#    candidate listing price, without needing a full causal model yet.
# 3. **Once that data exists — estimate price elasticity causally**, using
#    whatever historical price variation is genuinely exogenous (e.g. a past
#    platform-wide repricing event), rather than a naive price-vs-sales
#    regression on the current dataset.
# 4. **In parallel — pilot small, controlled A/B price tests** on the
#    highest-volume segments (Gen 8/10/11 B2C, given their transaction counts),
#    to validate the elasticity estimates from step 3 with clean causal evidence.
# 5. **Longer term — source competitor pricing** and fold it in as a
#    constraint/feature once the above are in place.
# 6. **Ultimate state — replace the forecasting objective with an optimization
#    objective**: given the demand curve from steps 2–4 and (eventually)
#    competitor context from step 5, choose the listing price that maximizes
#    expected profit per §13.2, rather than the price closest to recent
#    comparable sales.
# 
# ### 13.7 Suggested monitoring going forward
# 
# Track, per live cell, the gap between the routed-model point forecast and
# what that cell actually sold for once the month closes. This is the real
# "backtest MAE" computed live, and it is the cheapest way to catch the
# routing table going stale — and, once elasticity estimates exist, the same
# tracking extends naturally to monitoring realized profit against the
# optimizer's expected profit.
# 

# ## 14. Artifact manifest
# 
# Everything produced above is on disk under `./artifacts/`, organised by kind.
# The cell below lists exactly what was saved in this run, and also writes that
# listing itself to `artifacts/tables/00_artifact_manifest.json` -- a single
# file a colleague (or a future you) can open to see the complete contents of
# this run without opening the notebook at all.
# 

# In[39]:


manifest = []
print(f"Artifacts saved under: {ARTIFACTS_DIR.resolve()}\n")
for _sub in ARTIFACT_SUBDIRS:
    _subdir_path = ARTIFACTS_DIR / _sub
    _files = sorted(p.name for p in _subdir_path.glob("*") if p.is_file())
    manifest.append({"folder": _sub, "n_files": len(_files), "files": _files})
    print(f"{_sub}/  ({len(_files)} files)")
    for _f in _files:
        print(f"    {_f}")
    print()

save_json(manifest, "00_artifact_manifest", "tables")
print("Manifest written to artifacts/tables/00_artifact_manifest.json")


# When a prediction arrives:
# 
#     API receives (generation=11, storage_gb=128, grade="Grade B", customer_type="B2B", month=...)
# 
#     selector.lookup(routing, 11, "Grade B", 128, "B2B") returns {"population": "Gen11_B", "channel": "B2B", "family": "ridge"}
# 
#     API loads models/store/Gen11_B__B2B__ridge.joblib from memory and calls .predict()
# 
#     Returns the price + conformal interval from conformal_q.json for that same key
# 
# Different inputs → different model. A Gen 8 Grade C B2C device might use Gen8__B2C__ridge. A Gen 11 Grade A B2B device might use Gen11__B2B__lightgbm. Nothing about the request "picks a global model" — the routing table sends it to the right one.
