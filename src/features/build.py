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


def _shifted_rolling(
    s: pd.Series,
    window: int,
    min_periods: int,
    how: str,
) -> pd.Series:
    """
    Leakage-safe rolling aggregate: drop the current row (shift(1)), then roll
    a window of `window` observations, requiring at least `min_periods`.
    Returns a Series aligned to `s.index`.
    """
    rolled = s.shift(1).rolling(window, min_periods=min_periods)
    return getattr(rolled, how)()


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
    # `transform` keeps the result aligned to `out`'s RangeIndex, so no
    # reset_index is needed (and, as it turns out, none is valid here).
    g_price = out.groupby(SEG, dropna=False, observed=True)["total_price"]

    out["recent_price_30d"] = g_price.transform(
        lambda s: _shifted_rolling(s, window=30, min_periods=3, how="mean")
    )
    out["recent_volume_30d"] = g_price.transform(
        lambda s: _shifted_rolling(s, window=30, min_periods=3, how="count")
    )

    # --- fallback for rows with no rolling history ------------------------
    # CatBoost can swallow NaN, but Ridge cannot. Use the segment median for
    # price and zero for volume.
    seg_median = out.groupby(SEG, dropna=False, observed=True)["total_price"] \
                    .transform("median")
    out["recent_price_30d"]  = out["recent_price_30d"].fillna(seg_median)
    out["recent_volume_30d"] = out["recent_volume_30d"].fillna(0)

    # --- categorical typing ----------------------------------------------
    for c in ["generation", "grade", "customer_type"]:
        out[c] = out[c].astype("category")

    return out


def run() -> None:
    df = storage.read_parquet("interim", "listings.parquet")
    feat = build(df)
    storage.write_parquet(feat, "processed", "features.parquet")
    print(f"[features] OK {feat.shape[1] - 1} features, {len(feat)} rows")