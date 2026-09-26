"""Reconstruct predictions from a persisted model bundle.

Bundles are written by `pipelines/train_v2.py` and have the shape:

    {
      "family": str,                 # e.g. "RollingTrendRegression"
      "params": dict,                # factory kwargs
      "model": fitted estimator or None,
      "encoder": SmoothedTargetEncoder or None,
      "feature_columns": list[str],  # exact column order for model.predict
      "num_cols": list[str] | None,
      "cat_cols": list[str] | None,
      "trained_at": ISO,
      "n_train": int,
      "metrics": {"mae": ..., "rmse": ..., "mape": ..., ...},
      "smearing": float,             # correction for log-target bias
    }

`bundle_predict(bundle, row_dict) -> float` returns a price in EUR.

The supported families are:
    NaiveDecay              — rule-based, no fitted model
    RecentMedian            — rule-based, no fitted model
    RollingTrendRegression  — Ridge/OLS on encoded numerics + OOF cats
    CatBoost                — CatBoost on raw features + native cats
    CatBoost_MonotonicAge   — same but with monotone age constraint
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _row_to_frame(row: dict, columns: list[str]) -> pd.DataFrame:
    """Build a 1-row DataFrame with the given column order."""
    return pd.DataFrame([{c: row.get(c) for c in columns}])


def _predict_naive_decay(bundle: dict, row: dict) -> float:
    horizon = bundle.get("params", {}).get("horizon_months", 2)
    base = float(np.log(max(row["seg_roll_3m_median"], 1.0)))
    slope = float(row.get("seg_slope_6m") or 0.0)
    return float(np.exp(base + slope * horizon))


def _predict_recent_median(bundle: dict, row: dict) -> float:
    return float(np.exp(np.log(max(row["seg_roll_3m_median"], 1.0))))


def _predict_rolling_ridge(bundle: dict, row: dict) -> float:
    model = bundle["model"]
    enc = bundle["encoder"]
    num_cols = bundle["num_cols"]
    feature_columns = bundle["feature_columns"]

    # Build the numeric half
    num_frame = pd.DataFrame([{c: row.get(c, 0.0) for c in num_cols}]).astype(float)

    # Build the categorical half using the stored maps
    enc_frame = enc.transform(pd.DataFrame([{c: row.get(c) for c in enc.cats}]))

    X = pd.concat([num_frame, enc_frame], axis=1)
    # Align to the exact column order the model was trained on
    X = X.reindex(columns=feature_columns, fill_value=0.0)

    log_pred = float(model.predict(X.values)[0])
    return log_pred


def _predict_catboost(bundle: dict, row: dict) -> float:
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]
    X = _row_to_frame(row, feature_columns)
    # Ensure categorical columns have the right dtype for CatBoost
    for c in bundle.get("cat_cols", []):
        if c in X.columns:
            X[c] = X[c].astype(str)
    return float(model.predict(X)[0])


def bundle_predict(bundle: dict, row: dict) -> float:
    """Dispatch on the bundle's family. Returns a price in EUR.

    `row` is a dict of feature name → value. For rule-based families, the
    relevant keys are `seg_roll_3m_median` and `seg_slope_6m`. For fitted
    families, every column in `feature_columns` must be present.
    """
    family = bundle["family"]
    smearing = float(bundle.get("smearing", 1.0))

    if family == "NaiveDecay":
        price_log = _predict_naive_decay(bundle, row)
    elif family == "RecentMedian":
        price_log = _predict_recent_median(bundle, row)
    elif family == "RollingTrendRegression":
        log_pred = _predict_rolling_ridge(bundle, row)
        price_log = float(np.exp(log_pred))
    elif family in ("CatBoost", "CatBoost_MonotonicAge"):
        log_pred = _predict_catboost(bundle, row)
        price_log = float(np.exp(log_pred))
    else:
        raise ValueError(f"Unknown family in bundle: {family}")

    return price_log * smearing


def bundle_metadata(bundle: dict) -> dict:
    """Return the non-model fields, for logging and debugging."""
    return {
        k: v for k, v in bundle.items()
        if k not in ("model", "encoder")
    }
