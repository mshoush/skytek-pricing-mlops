"""Static identity, composition, and age features.

Mirrors `add_static_features` in the analysis notebook. Nothing here depends
on the target, so there is no leakage risk.

Column convention: the canonical grade column in the v2 pipeline is
`appearance` (the notebook's name for it, and the name the API's
`_feature_row` and the spec's interaction features expect). Legacy interim
frames may still carry `grade` — this module normalises both to
`appearance` at entry, so downstream code only ever sees one name.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GRADE_ORDER = {"Grade A": 0, "Grade B": 1, "Grade C": 2}


def _normalise_grade_column(out: pd.DataFrame) -> pd.DataFrame:
    """Make sure `appearance` exists and is a plain string column.

    Order of preference:
        1. `appearance` already present → use it.
        2. `grade` present, no `appearance` → copy `grade` to `appearance`.
        3. Neither → raise.
    """
    if "appearance" in out.columns:
        pass
    elif "grade" in out.columns:
        out["appearance"] = out["grade"]
    else:
        raise KeyError(
            "neither 'appearance' nor 'grade' present in the input frame; "
            "check the preprocessor's output columns"
        )
    return out


def add_static_features(
    frame: pd.DataFrame,
    min_date: pd.Timestamp,
) -> pd.DataFrame:
    out = frame.copy()

    # ---- canonical grade column -----------------------------------------
    out = _normalise_grade_column(out)

    # Ensure `grade_ord` exists (A=0, B=1, C=2). The preprocessor normally
    # provides this, but we guard so the interaction features always work.
    if "grade_ord" not in out.columns:
        out["grade_ord"] = (
            out["appearance"].map(GRADE_ORDER).astype("Int64")
        )

    # ---- age / tenure ----------------------------------------------------
    # Raw age in days. Clipped at 1 so any downstream log() is safe.
    out["age_at_sale_days"] = (
        (out["sale_date"] - out["release_date"]).dt.days.clip(lower=1)
    )

    # Age in months. 30.44 is the long-run average days per month, so the
    # feature is unbiased across the whole dataset.
    out["age_months"] = out["age_at_sale_days"] / 30.44

    # ---- launch price in log space ---------------------------------------
    if "launch_price" in out.columns:
        out["log_launch_price"] = np.log1p(out["launch_price"])

    # ---- calendar-time index ---------------------------------------------
    # Integer months since the dataset begins. Monotonic, no wrapping.
    out["ym_idx"] = (
        (out["sale_date"].dt.year - min_date.year) * 12
        + (out["sale_date"].dt.month - min_date.month)
    )

    # ---- categorical interaction strings ---------------------------------
    # CatBoost picks up cross-feature effects without an explosion of dummies.
    out["gen_grade"]          = out["generation"].astype(str) + "_" + out["appearance"].astype(str)
    out["channel_grade"]      = out["customer_type"].astype(str) + "_" + out["appearance"].astype(str)
    out["gen_storage"]        = out["generation"].astype(str) + "_" + out["storage_gb"].astype(str)
    out["gen_customer"]       = out["generation"].astype(str) + "_" + out["customer_type"].astype(str)
    out["storage_appearance"] = out["storage_gb"].astype(str) + "_" + out["appearance"].astype(str)

    # ---- categorical typing for composition features ---------------------
    for col in ("sale_country", "color"):
        if col in out.columns:
            out[col] = out[col].astype("category")

    return out