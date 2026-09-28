"""Model families with graceful fallback if boosting libs are absent.

Two interfaces coexist here:

1. **sklearn Pipeline** (`build_family`, `available_families`) — the
   currently-deployed pipeline interface. Builds
   `Pipeline([preprocessor, estimator])` and returns a fitted object.

2. **Closures** (`make_*_fit_predict`, `naive_decay_fit_predict`,
   `recent_median_fit_predict`, and the registry `build_family_closure`) —
   the research methodology interface. Each closure captures a family's
   parameters and returns a `fit_predict(train_df, val_df, features, cats,
   model_sink=None)` callable, so every family plugs into the rolling
   backtest identically.

The two coexist so the pipeline migration can switch over without a
flag day.
"""
from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

from src import config
from src.models.encoders import encode_linear


# Global constants for the closure families.
RANDOM_STATE = 42
DEFAULT_HORIZON_MONTHS = 2


def _forecast_horizon_months() -> int:
    try:
        return int(config.schema()["time"]["horizon_months"])
    except Exception:
        return DEFAULT_HORIZON_MONTHS


# =========================================================================
# Interface 1 — sklearn Pipeline (currently deployed)
# =========================================================================
def _try_import(module: str):
    try:
        return importlib.import_module(module)
    except Exception:
        return None


def _preprocessor(numerical, categorical):
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.impute import SimpleImputer
    num = Pipeline([("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore",
                                         sparse_output=False))])
    return ColumnTransformer([("num", num, numerical),
                              ("cat", cat, categorical)])


def _wrap(spec: dict, module: str | None) -> Any:
    cls_name = spec["class"]
    if module is None:
        if cls_name == "Ridge":
            return Ridge(**spec.get("params", {}))
        if cls_name == "LinearRegression":
            return LinearRegression(**spec.get("params", {}))
        raise ImportError(f"family {cls_name} requires optional dependency")
    mod = _try_import(module)
    if mod is None:
        return Ridge(alpha=1.0)
    return getattr(mod, cls_name)(**spec.get("params", {}))


def build_family(family: str, numerical: list[str], categorical: list[str]):
    from sklearn.pipeline import Pipeline
    spec = config.models()["families"][family]
    module = spec.get("module")
    est = _wrap(spec, module)
    return Pipeline([("prep", _preprocessor(numerical, categorical)),
                     ("model", est)])


def available_families() -> list[str]:
    return list(config.models()["families"].keys())


# =========================================================================
# Interface 2 — closure-based families (research methodology)
#
# Signature for every closure:
#     fit_predict(train_df, val_df, features, cats, model_sink=None)
#         -> (train_pred_log, val_pred_log)
#
# When `model_sink` is provided, it is populated with the fitted estimator
# and any metadata needed to reconstruct predictions later.
# =========================================================================
def naive_decay_fit_predict(train_df, val_df, features, cats, model_sink=None):
    """Rule-based: segment median log1p-price + segment log-slope × horizon.

    Targets are log1p; predictions are inverted by `expm1` in `backtest.metrics`.
    """
    horizon = _forecast_horizon_months()

    def _predict(frame):
        base = np.log1p(frame["seg_roll_3m_median"].clip(lower=0.0))
        return (base + frame["seg_slope_6m"].fillna(0) * horizon).values

    if model_sink is not None:
        model_sink["family"] = "NaiveDecay"
        model_sink["horizon_months"] = horizon
        model_sink["feature_columns"] = ["seg_roll_3m_median", "seg_slope_6m"]
    return _predict(train_df), _predict(val_df)


def recent_median_fit_predict(train_df, val_df, features, cats, model_sink=None):
    """Rule-based: segment median log1p-price, no trend adjustment."""
    def _predict(frame):
        return np.log1p(frame["seg_roll_3m_median"].clip(lower=0.0)).values

    if model_sink is not None:
        model_sink["family"] = "RecentMedian"
        model_sink["feature_columns"] = ["seg_roll_3m_median"]
    return _predict(train_df), _predict(val_df)

def make_ridge_fit_predict(alpha=None, encoder_type="target", smoothing=20.0):
    """Linear model on log-price with OOF target-encoded categoricals.

    The fitted encoder is captured in `model_sink["encoder"]` so predictions
    can be reconstructed from the persisted bundle. Without this, the stored
    Ridge would have no way to encode new inputs.
    """
    from src.models.encoders import SmoothedTargetEncoder

    def fit_predict(train_df, val_df, features, cats, model_sink=None):
        num_cols = [f for f in features if f not in cats]

        enc = SmoothedTargetEncoder(
            cats, target_col="log_price",
            smoothing=smoothing, n_folds=5, seed=RANDOM_STATE,
        )
        Xtr_cat = enc.fit_transform_oof(train_df).reset_index(drop=True)
        Xva_cat = enc.transform(val_df).reset_index(drop=True)

        Xtr_num = train_df[num_cols].astype(float).reset_index(drop=True)
        Xva_num = val_df[num_cols].astype(float).reset_index(drop=True)

        Xtr = pd.concat([Xtr_num, Xtr_cat], axis=1)
        Xva = pd.concat([Xva_num, Xva_cat], axis=1)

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
            model_sink["num_cols"] = num_cols
            model_sink["cat_cols"] = list(cats)
            model_sink["encoder"] = enc  # ← save for reconstruction
        return model.predict(Xtr.values), model.predict(Xva.values)
    return fit_predict


def make_catboost_fit_predict(params):
    """CatBoost on log-price with native categorical handling."""
    def fit_predict(train_df, val_df, features, cats, model_sink=None):
        from catboost import CatBoostRegressor
        kwargs = {"random_seed": RANDOM_STATE,
                  "allow_writing_files": False}
        kwargs.update(params)
        kwargs.setdefault("verbose", 0)
        model = CatBoostRegressor(**kwargs)
        model.fit(train_df[features], train_df["log_price"],
                  cat_features=cats)
        if model_sink is not None:
            model_sink["model"] = model
            model_sink["family"] = "CatBoost"
            model_sink["params"] = params
            model_sink["feature_columns"] = list(features)
            model_sink["cat_features"] = list(cats)
        return model.predict(train_df[features]), model.predict(val_df[features])
    return fit_predict


def make_catboost_monotone_fit_predict(params, features,
                                        monotone_feature="age_months",
                                        direction=-1):
    """CatBoost with a monotone age → price constraint.

    Forces the model never to predict a higher price for an older device
    (all else equal). Encodes physical intuition and typically halves the
    overfit gap on thin segments.
    """
    mc = [direction if f == monotone_feature else 0 for f in features]

    def fit_predict(train_df, val_df, feats, cats, model_sink=None):
        from catboost import CatBoostRegressor
        kwargs = {"random_seed": RANDOM_STATE,
                  "allow_writing_files": False,
                  "monotone_constraints": mc}
        # `params` may contain pipeline metadata (monotone_feature,
        # monotone_direction) that is not a valid CatBoost kwarg.
        # Filter to the keys CatBoost actually accepts.
        for k, v in params.items():
            if k in ("monotone_feature", "monotone_direction"):
                continue
            kwargs[k] = v
        kwargs.setdefault("verbose", 0)
        model = CatBoostRegressor(**kwargs)
        model.fit(train_df[feats], train_df["log_price"],
                  cat_features=cats)
        if model_sink is not None:
            model_sink["model"] = model
            model_sink["family"] = "CatBoost_MonotonicAge"
            model_sink["params"] = params
            model_sink["monotone_constraints"] = mc
            model_sink["feature_columns"] = list(feats)
            model_sink["cat_features"] = list(cats)
        return model.predict(train_df[feats]), model.predict(val_df[feats])
    return fit_predict


def build_family_closure(family: str, params: dict, features: list[str]):
    """Return a `fit_predict` closure for the given family name and params."""
    if family == "naive_decay":
        return naive_decay_fit_predict
    if family == "recent_median":
        return recent_median_fit_predict
    if family == "rolling_ridge":
        return make_ridge_fit_predict(
            alpha=params.get("alpha"),
            encoder_type=params.get("encoder_type", "target"),
            smoothing=params.get("smoothing", 20.0),
        )
    if family == "rolling_catboost":
        return make_catboost_fit_predict(params)
    if family == "rolling_catboost_mono":
        return make_catboost_monotone_fit_predict(
            params=params,
            features=features,
            monotone_feature=params.get("monotone_feature", "age_months"),
            direction=params.get("monotone_direction", -1),
        )
    raise KeyError(
        f"Unknown family '{family}'. Available: "
        f"naive_decay, recent_median, rolling_ridge, "
        f"rolling_catboost, rolling_catboost_mono"
    )
