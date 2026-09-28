"""Point-in-time segment statistics — mirrors skytek_pricing.py §11.

`latest_segment_stats(base_df, as_of_month)` computes per-segment
`seg_prev_month_median`, `seg_roll_3m_median`, `seg_roll_6m_median`,
`seg_momentum_3m`, `seg_slope_6m` as of a given month, using only
observations at or before that month.

This is the *inference-time* counterpart to `add_segment_dynamics`:
`add_segment_dynamics` builds features for a historical row dated M using
data through M − horizon (correct for training); `latest_segment_stats`
builds features for a *future* month using data through the last observed
month (correct for forecasting).

Both must produce the same column set — that is what makes the routed
model's inputs at inference time match its inputs at training time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.spec import SEG_KEYS, SEGMENT_FEATURES


def latest_segment_stats(
    base_df: pd.DataFrame,
    as_of_month: pd.Timestamp,
    keys: list[str] | None = None,
) -> pd.DataFrame:
    """Return one row per segment, with the 5 seg_* features as of
    `as_of_month` (inclusive).

    Segments that never appeared before `as_of_month` are omitted —
    `build_forecast_rows` handles them via its hierarchical fallback.
    """
    keys = list(keys or SEG_KEYS)
    as_of_month = pd.Timestamp(as_of_month).to_period("M").to_timestamp()

    if "sale_month" not in base_df.columns:
        base_df = base_df.copy()
        base_df["sale_month"] = (
            pd.to_datetime(base_df["sale_date"]).dt.to_period("M").dt.to_timestamp()
        )

    hist = base_df[base_df["sale_month"] <= as_of_month].copy()
    if hist.empty:
        return pd.DataFrame(columns=keys + SEGMENT_FEATURES)

    seg_month = (
        hist.groupby(keys + ["sale_month"], observed=True)["total_price"]
            .median().rename("median").reset_index()
            .sort_values(keys + ["sale_month"])
    )
    seg_month["log_med"] = np.log(seg_month["median"].clip(lower=1e-12))

    rows = []
    for key, g in seg_month.groupby(keys, observed=True):
        g = g.sort_values("sale_month").reset_index(drop=True)
        if g.empty:
            continue

        last3 = g.tail(3)
        last6 = g.tail(6)
        roll_3m = float(last3["median"].median())
        roll_6m = float(last6["median"].median())
        momentum = (roll_3m / roll_6m) - 1.0 if roll_6m > 0 else 0.0

        if len(last6) >= 3:
            x = ((last6["sale_month"] - last6["sale_month"].iloc[0])
                 .dt.days / 30.44).to_numpy()
            y = last6["log_med"].to_numpy()
            if len(np.unique(x)) >= 2 and np.isfinite(x).all() and np.isfinite(y).all():
                slope = float(np.polyfit(x, y, 1)[0])
            else:
                slope = 0.0
        else:
            slope = 0.0

        if not isinstance(key, tuple):
            key = (key,)

        row = dict(zip(keys, key, strict=False))
        row.update({
            "seg_prev_month_median": float(g["median"].iloc[-1]),
            "seg_roll_3m_median":    roll_3m,
            "seg_roll_6m_median":    roll_6m,
            "seg_momentum_3m":       momentum,
            "seg_slope_6m":          slope,
        })
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=keys + SEGMENT_FEATURES)
    return pd.DataFrame(rows)