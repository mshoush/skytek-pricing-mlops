"""Feature-engineering orchestrator.

Order matters:
    1. static features (identity, age, interactions)
    2. calendar features
    3. horizon-aware segment dynamics (uses `sale_month`, `total_price`)
    4. hierarchical fallback for cold-start NaN
    5. target transform log1p -> `log_price`

The `horizon_months` value passed to `add_segment_dynamics` must match the
`horizon_months` used by the backtest and by the forecast. A mismatch would
leave a leak-free pipeline that is nevertheless calibrated to a different
horizon than the one being forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, storage
from src.features.calendar import add_calendar_features
from src.features.segment_dynamics import (
    add_segment_dynamics,
    assert_no_nan,
    fill_level_features,
)
from src.features.static import add_static_features


def build(
    df: pd.DataFrame,
    horizon_months: int | None = None,
    min_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    if horizon_months is None:
        horizon_months = int(config.schema()["time"]["horizon_months"])
    out = df.copy()

    # Invariant from `clean.py`: no non-positive prices reach this step.
    if (out["total_price"] <= 0).any():
        raise ValueError(
            "Non-positive prices reached feature engineering — "
            "check src.preprocessing.clean."
        )

    if min_date is None:
        min_date = out["sale_date"].min()

    out = add_static_features(out, min_date)
    out = add_calendar_features(out, min_date)
    out = add_segment_dynamics(out, horizon=horizon_months)

    # Hierarchical fallback for cold-start NaN in the seg_* level features.
    # Matches the notebook's `add_segment_dynamics` post-processing.
    out = fill_level_features(out, horizon=horizon_months)
    assert_no_nan(out)

    # Target transform: log1p in, expm1 out.
    out["log_price"] = np.log1p(out["total_price"])

    return out


def run() -> None:
    df = storage.read_parquet("interim", "listings.parquet")
    horizon = int(config.schema()["time"]["horizon_months"])
    feat = build(df, horizon_months=horizon)
    storage.write_parquet(feat, "processed", "features.parquet")
    print(
        f"[features] OK {feat.shape[1]} columns, {len(feat)} rows "
        f"(horizon={horizon} months, NaN-free segment features)"
    )


if __name__ == "__main__":
    run()