"""Cyclic calendar encodings.

Kept for ablation. By default the model feature set uses `ym_idx` instead
(see notebook section 4): `ym_idx` already captures the trend, and adding
month-sin/cos gave no measurable improvement while adding extrapolation
risk for out-of-window months.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_calendar_features(
    frame: pd.DataFrame,
    min_date: pd.Timestamp,
) -> pd.DataFrame:
    out = frame.copy()

    out["year"]    = out["sale_date"].dt.year
    out["month"]   = out["sale_date"].dt.month
    out["dow"]     = out["sale_date"].dt.dayofweek
    out["week"]    = out["sale_date"].dt.isocalendar().week.astype(int)
    out["quarter"] = out["sale_date"].dt.quarter.astype(int)

    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    out["dow_sin"]   = np.sin(2 * np.pi * out["dow"]   / 7)
    out["dow_cos"]   = np.cos(2 * np.pi * out["dow"]   / 7)

    out["trend_idx"] = (
        (out["sale_date"].dt.year - min_date.year) * 12
        + (out["sale_date"].dt.month - min_date.month)
    )

    return out