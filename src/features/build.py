"""Feature engineering.

Everything here is deterministic and leakage-free: rolling features are
computed on strictly earlier observations via shift(1) *within each segment*.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import storage

# Segment key used for all per-segment aggregates. Mirrors
# `schema.yaml -> segment_keys`.
SEG = ["generation", "grade", "storage_gb", "customer_type"]


def _shifted_rolling(s, window, min_periods, how):
    """Leakage-safe rolling aggregate on strictly earlier observations."""
    rolled = s.shift(1).rolling(window, min_periods=min_periods)
    return getattr(rolled, how)()


def _time_rolling_stat(df, value_col, how, window_days, min_periods):
    """Time-windowed leakage-safe rolling stat per segment.

    For each row i: use only rows j < i (strictly earlier in time within the
    segment), then apply a rolling window of `window_days` keyed on sale_date.
    Returns a Series aligned to df.index.
    """
    out = pd.Series(index=df.index, dtype=float)
    for _, grp in df.groupby(SEG, observed=True, dropna=False):
        g = grp.sort_values("sale_date")
        s = g.set_index("sale_date")[value_col].shift(1)
        rolled = s.rolling(f"{window_days}D", min_periods=min_periods)
        out.loc[g.index] = getattr(rolled, how)().values
    return out


def _segment_log_slope(df, window_days=180, min_periods=5):
    """OLS slope of log(price) vs. days over the trailing window, per row.

    Leakage-safe: row i's slope uses only rows strictly earlier than i.
    Returns a Series aligned to df.index; NaN where fewer than `min_periods`
    earlier observations exist in the window.
    """
    out = pd.Series(index=df.index, dtype=float)
    for _, grp in df.groupby(SEG, observed=True, dropna=False):
        g = grp.sort_values("sale_date")
        times = g["sale_date"].reset_index(drop=True)
        log_p = np.log(g["total_price"].clip(lower=1.0).values)
        n = len(g)
        slopes = np.full(n, np.nan)
        for i in range(1, n):
            cutoff = times.iloc[i] - pd.Timedelta(days=window_days)
            mask = (times.iloc[:i] >= cutoff).values
            if mask.sum() < min_periods:
                continue
            x = (times.iloc[:i][mask] - cutoff).dt.days.values.astype(float)
            y = log_p[:i][mask]
            xm, ym = x.mean(), y.mean()
            denom = ((x - xm) ** 2).sum()
            if denom > 0:
                slopes[i] = ((x - xm) * (y - ym)).sum() / denom
        out.loc[g.index] = slopes
    return out


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.sort_values("sale_date").reset_index(drop=True)

    # --- age / tenure ------------------------------------------------------
    out["age_at_sale_days"] = (
        (out["sale_date"] - out["release_date"]).dt.days.clip(lower=1)
    )
    out["months_on_market"] = out["age_at_sale_days"] / 30.44

    # --- calendar ----------------------------------------------------------
    out["month_sin"] = np.sin(2 * np.pi * out["sale_date"].dt.month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["sale_date"].dt.month / 12.0)
    out["quarter"]   = out["sale_date"].dt.quarter.astype(int)

    # --- per-segment rolling features -------------------------------------
    g_price = out.groupby(SEG, dropna=False, observed=True)["total_price"]

    out["recent_price_30d"] = g_price.transform(
        lambda s: _shifted_rolling(s, window=30, min_periods=3, how="mean")
    )
    out["recent_volume_30d"] = g_price.transform(
        lambda s: _shifted_rolling(s, window=30, min_periods=3, how="count")
    )

    # --- fallback for rows with no rolling history ------------------------
    seg_median = out.groupby(SEG, dropna=False, observed=True)["total_price"] \
                    .transform("median")
    out["recent_price_30d"]  = out["recent_price_30d"].fillna(seg_median)
    out["recent_volume_30d"] = out["recent_volume_30d"].fillna(0)

    # --- research-methodology features (baselines consume these) ----------
    out["seg_roll_3m_median"] = _time_rolling_stat(
        out, value_col="total_price", how="median",
        window_days=90, min_periods=3,
    )
    out["seg_roll_3m_median"] = out["seg_roll_3m_median"].fillna(seg_median)

    out["seg_slope_6m"] = _segment_log_slope(
        out, window_days=180, min_periods=5,
    )
    out["seg_slope_6m"] = out["seg_slope_6m"].fillna(0.0)

    # --- categorical typing ----------------------------------------------
    for c in ["generation", "grade", "customer_type"]:
        out[c] = out[c].astype("category")

    return out


def run() -> None:
    df = storage.read_parquet("interim", "listings.parquet")
    feat = build(df)
    storage.write_parquet(feat, "processed", "features.parquet")
    print(f"[features] OK {feat.shape[1] - 1} features, {len(feat)} rows")
