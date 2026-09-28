"""Reconstruct predictions from a persisted model bundle.

Bundles are written by `pipelines/train_v2.py`. Targets are `log1p(price)`,
so the log-space predictions are inverted with `expm1` — matching the
notebook exactly.

Family names may arrive in either the notebook's CamelCase form or the
routing table's snake_case form; both are accepted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_FAMILY_ALIASES = {
    "naive_decay":            "NaiveDecay",
    "recent_median":          "RecentMedian",
    "rolling_ridge":          "RollingTrendRegression",
    "ridge":                  "RidgeLinear",               # ← changed
    "linear":                 "RidgeLinear",               # ← changed
    "rolling_catboost":       "CatBoost",
    "rolling_catboost_tuned": "CatBoost",
    "rolling_catboost_mono":  "CatBoost_MonotonicAge",
    "naivedecay":             "NaiveDecay",
    "recentmedian":           "RecentMedian",
    "rollingtrendregression": "RollingTrendRegression",
    "catboost":               "CatBoost",
    "catboost_monotonicage":  "CatBoost_MonotonicAge",
}

def _normalise_family(name):
    if name is None:
        return None
    return _FAMILY_ALIASES.get(str(name).lower(), name)


def _row_to_frame(row: dict, columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{c: row.get(c) for c in columns}])


def _predict_naive_decay(bundle: dict, row: dict) -> float:
    """Return a price in EUR (not log)."""
    horizon = bundle.get("params", {}).get("horizon_months", 2)
    base = float(np.log1p(max(row["seg_roll_3m_median"], 0.0)))
    slope = float(row.get("seg_slope_6m") or 0.0)
    return float(np.expm1(base + slope * horizon))


def _predict_recent_median(bundle: dict, row: dict) -> float:
    """Return a price in EUR (not log)."""
    return float(max(row["seg_roll_3m_median"], 0.0))


def _predict_rolling_ridge(bundle: dict, row: dict) -> float:
    """Return the log1p-price prediction (caller expm1's it)."""
    model = bundle["model"]
    enc = bundle["encoder"]
    num_cols = bundle["num_cols"]
    feature_columns = bundle["feature_columns"]

    num_frame = pd.DataFrame([{c: row.get(c, 0.0) for c in num_cols}]).astype(float)
    enc_frame = enc.transform(pd.DataFrame([{c: row.get(c) for c in enc.cats}]))

    X = pd.concat([num_frame, enc_frame], axis=1)
    X = X.reindex(columns=feature_columns, fill_value=0.0)
    return float(model.predict(X.values)[0])

def _predict_sklearn_bundle(bundle: dict, row: dict) -> float:
    """Shared helper for bundles with {model, numerical, categorical}.
    The fitted pipeline handles encoding internally."""
    model = bundle["model"]
    cols = bundle.get("numerical", []) + bundle.get("categorical", [])
    X = pd.DataFrame([{c: row.get(c) for c in cols}])
    for c in bundle.get("categorical", []):
        if c in X.columns:
            X[c] = X[c].astype(str)
    return float(model.predict(X)[0])


def _predict_catboost(bundle, row):
    return _predict_sklearn_bundle(bundle, row)


def _predict_ridge_linear(bundle, row):
    return _predict_sklearn_bundle(bundle, row)


def bundle_predict(bundle: dict, row: dict) -> float:
    """Dispatch on the bundle's family. Returns a price in EUR."""
    family = _normalise_family(bundle["family"])
    smearing = float(bundle.get("smearing", 1.0))

    if family == "NaiveDecay":
        price = _predict_naive_decay(bundle, row)
    elif family == "RecentMedian":
        price = _predict_recent_median(bundle, row)
    elif family == "RollingTrendRegression":
        price = float(np.expm1(_predict_rolling_ridge(bundle, row)))
    elif family == "RidgeLinear":                          # ← new
        price = float(np.expm1(_predict_ridge_linear(bundle, row)))
    elif family in ("CatBoost", "CatBoost_MonotonicAge"):
        price = float(np.expm1(_predict_catboost(bundle, row)))
    else:
        raise ValueError(f"Unknown family in bundle: {family!r}")
    return price * smearing


def bundle_metadata(bundle: dict) -> dict:
    return {k: v for k, v in bundle.items() if k not in ("model", "encoder")}