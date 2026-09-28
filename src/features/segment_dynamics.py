"""Point-in-time segment dynamics with a hierarchical fallback.

Companion to the notebook's `add_segment_dynamics`. The notebook asserts
that no NaN remains in the level features after its hierarchical fallback;
the pipeline that produced `data/processed/features.parquet` did not run
that fallback, leaving ~4% of rows (mostly cold-start months) with NaN in
`seg_prev_month_median`, `seg_roll_3m_median`, `seg_roll_6m_median`.

`fill_level_features` closes that gap. Given a features frame with the
`seg_*` level columns already computed, it fills every NaN using a
strictly backward-looking hierarchical lookup, walking the chain:

    1. exact segment            (gen, storage, grade_ord, customer)
    2. gen + grade + customer
    3. gen + grade
    4. gen
    5. global

at cutoff = sale_month − horizon. If that still yields NaN (dataset
warm-up, no prior data at all), it retries at cutoff = sale_month
(relaxed) and, as a last resort, fills with the global median over all
available data — a documented warm-up compromise.

Trend features (`seg_momentum_3m`, `seg_slope_6m`) are filled with 0.0 —
a deliberately neutral value — matching the notebook.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.spec import SEG_KEYS, SEGMENT_FEATURES

LEVEL_COLS = [
    "seg_prev_month_median",
    "seg_roll_3m_median",
    "seg_roll_6m_median",
]
TREND_COLS = ["seg_momentum_3m", "seg_slope_6m"]


# =============================================================================
# Point-in-time segment dynamics — mirrors skytek_pricing.py §4.3
# =============================================================================

def add_segment_dynamics(frame: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Compute per-row segment dynamics at a fixed forecast horizon.

    For a row dated month M, every `seg_*` feature is built from data
    through M − horizon (leak-free for training). The output has the same
    column set as `latest_segment_stats` so training and inference agree.

    Level features may still be NaN after this call — for the earliest
    rows of a segment's history there is no prior month to draw from.
    `fill_level_features` closes that gap; `build.py` calls both.
    """
    if horizon < 0:
        raise ValueError("horizon must be >= 0")

    out = frame.copy()

    if "sale_month" not in out.columns:
        out["sale_month"] = (
            pd.to_datetime(out["sale_date"]).dt.to_period("M").dt.to_timestamp()
        )
    out["sale_month"] = pd.to_datetime(out["sale_month"])

    seg_month = (
        out.groupby(SEG_KEYS + ["sale_month"], observed=True)["total_price"]
            .median().rename("median").reset_index()
            .sort_values(SEG_KEYS + ["sale_month"])
    )

    g = seg_month.groupby(SEG_KEYS, observed=True)["median"]
    seg_month["seg_prev_month_median"] = g.shift(horizon)
    seg_month["seg_roll_3m_median"]    = g.transform(
        lambda s: s.shift(horizon).rolling(3, min_periods=1).median())
    seg_month["seg_roll_6m_median"]    = g.transform(
        lambda s: s.shift(horizon).rolling(6, min_periods=1).median())
    seg_month["seg_momentum_3m"] = (
        seg_month["seg_roll_3m_median"] / seg_month["seg_roll_6m_median"] - 1.0
    )

    seg_month["log_med"] = np.log(seg_month["median"].clip(lower=1e-12))
    seg_month["log_med_diff"] = (
        seg_month.groupby(SEG_KEYS, observed=True)["log_med"].diff()
    )
    seg_month["seg_slope_6m"] = (
        seg_month.groupby(SEG_KEYS, observed=True)["log_med_diff"]
            .transform(lambda s: s.shift(horizon).rolling(6, min_periods=3).mean())
    )

    out = (
        out.drop(columns=[c for c in SEGMENT_FEATURES if c in out.columns],
                 errors="ignore")
           .merge(seg_month[SEG_KEYS + ["sale_month"] + SEGMENT_FEATURES],
                  on=SEG_KEYS + ["sale_month"], how="left")
    )
    return out

def _medians_at_cutoff(source: pd.DataFrame, cutoff: pd.Timestamp) -> dict:
    """Return hierarchical median lookups from data ≤ cutoff.

    Always returns the same shape so callers can index unconditionally,
    even when the history before `cutoff` is empty.
    """
    hist = source[source["sale_month"] <= cutoff]
    out = {
        "exact":              {},
        "gen_grade_customer": {},
        "gen_grade":          {},
        "generation":         {},
        "global":             np.nan,
    }
    if hist.empty:
        return out

    out["exact"] = (
        hist.groupby(SEG_KEYS, observed=True)["total_price"].median().to_dict()
    )
    out["gen_grade_customer"] = (
        hist.groupby(["generation", "grade_ord", "customer_type"], observed=True)
            ["total_price"].median().to_dict()
    )
    out["gen_grade"] = (
        hist.groupby(["generation", "grade_ord"], observed=True)
            ["total_price"].median().to_dict()
    )
    out["generation"] = (
        hist.groupby(["generation"], observed=True)
            ["total_price"].median().to_dict()
    )
    out["global"] = float(hist["total_price"].median())
    return out


def _lookup(lookups: dict, key: tuple) -> float:
    """Walk the hierarchical chain; return the first non-NaN value."""
    gen, storage, grade_ord, customer = key
    for v in (
        lookups["exact"].get((gen, storage, grade_ord, customer)),
        lookups["gen_grade_customer"].get((gen, grade_ord, customer)),
        lookups["gen_grade"].get((gen, grade_ord)),
        lookups["generation"].get(gen),
        lookups["global"],
    ):
        if v is not None and not pd.isna(v):
            return float(v)
    return float("nan")


def fill_level_features(
    frame: pd.DataFrame,
    horizon: int = 2,
    price_col: str = "total_price",
) -> pd.DataFrame:
    """Fill NaN in the three `seg_*` level columns using a hierarchical
    backward-looking fallback. Returns a new frame; the original is unchanged.

    Parameters
    ----------
    frame : pd.DataFrame
        Must contain SEG_KEYS, `sale_month`, `total_price`, and the three
        level columns (which may contain NaN).
    horizon : int
        Forecast horizon used when the features were originally computed.
        The strict hierarchical lookup uses data ≤ sale_month − horizon.
    price_col : str
        Column to take medians from. Defaults to `total_price`.
    """
    out = frame.copy()

    required = set(SEG_KEYS) | {"sale_month", price_col} | set(LEVEL_COLS)
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")

    out["sale_month"] = pd.to_datetime(out["sale_month"])

    # Rows whose segment key contains NaN cannot be filled and are dropped.
    bad_keys = out[SEG_KEYS].isna().any(axis=1)
    if bad_keys.any():
        print(f"[segment_dynamics] dropping {int(bad_keys.sum())} rows with "
              f"NaN segment keys")
        out = out[~bad_keys].reset_index(drop=True)

    source = out[SEG_KEYS + ["sale_month", price_col]].copy()

    # Global median as the last resort (uses ALL data — documented warm-up
    # compromise, only ever hit for the earliest rows in the dataset).
    global_fallback = float(source[price_col].median())

    mask = out[LEVEL_COLS].isna().any(axis=1)
    if not mask.any():
        return out

    # Cache lookups by cutoff month — one computation per distinct month.
    cache_strict: dict[pd.Timestamp, dict] = {}
    cache_relaxed: dict[pd.Timestamp, dict] = {}

    for idx in out.index[mask]:
        row = out.loc[idx]
        sale_month = row["sale_month"]

        key = (
            int(row["generation"]),
            int(row["storage_gb"]),
            int(row["grade_ord"]),
            str(row["customer_type"]),
        )

        # --- strict: data ≤ sale_month − horizon ---
        cutoff_strict = (sale_month - pd.DateOffset(months=horizon)) \
                            .to_period("M").to_timestamp()
        if cutoff_strict not in cache_strict:
            cache_strict[cutoff_strict] = _medians_at_cutoff(source, cutoff_strict)
        value = _lookup(cache_strict[cutoff_strict], key)

        # --- relaxed: data ≤ sale_month (warm-up compromise) ---
        if pd.isna(value):
            cutoff_relaxed = sale_month.to_period("M").to_timestamp()
            if cutoff_relaxed not in cache_relaxed:
                cache_relaxed[cutoff_relaxed] = _medians_at_cutoff(source, cutoff_relaxed)
            value = _lookup(cache_relaxed[cutoff_relaxed], key)

        # --- last resort: global median over ALL data ---
        if pd.isna(value):
            value = global_fallback

        # Fill only the level columns that are actually NaN
        for col in LEVEL_COLS:
            if pd.isna(out.at[idx, col]):
                out.at[idx, col] = float(value)

    # Trend columns: 0.0 is the neutral value (matches the notebook)
    for col in TREND_COLS:
        if col in out.columns:
            out[col] = out[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return out


def assert_no_nan(frame: pd.DataFrame) -> None:
    """Raise if any `seg_*` column still contains NaN."""
    bad = frame[LEVEL_COLS + TREND_COLS].isna().sum()
    bad = bad[bad > 0]
    if not bad.empty:
        raise AssertionError(
            f"segment dynamics still contain NaN after fill:\n{bad}"
        )