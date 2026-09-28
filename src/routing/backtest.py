"""Rolling-origin backtest with a fixed horizon.

For each fold, we train on all data up to T, hold out [T, T+horizon), and score.
Targets are log-prices; predictions are converted back with a smearing
correction for the mean.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.models.families import build_family


@dataclass
class FoldResult:
    fold: int
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_train: int
    n_test: int
    mae: float
    rmse: float
    mape: float
    smearing: float


def _smearing(residuals: np.ndarray) -> float:
    return float(np.mean(np.exp(residuals)))


def run_backtest(
    df: pd.DataFrame,
    population_filter: dict,
    channel: str,
    family: str,
    numerical: list[str],
    categorical: list[str],
    folds: int = 4,
    horizon_months: int = 2,
    min_train_months: int = 12,
    target_col: str = "total_price",
) -> tuple[list[FoldResult], pd.DataFrame]:
    """
    Returns (fold results, out-of-sample predictions with columns:
              [sale_date, segment_key, y_true, y_pred, fold])
    """
    d = df.copy()

    # population filter
    gens = population_filter.get("gens")
    grades = population_filter.get("grades")
    if gens:
        d = d[d["generation"].astype(int).isin(gens)]
    if grades:
        d = d[d["grade"].astype(str).isin(grades)]

    # channel filter
    if channel != "Combined":
        d = d[d["customer_type"].astype(str) == channel]

    if len(d) < 50:
        return [], pd.DataFrame()

    d = d.sort_values("sale_date").reset_index(drop=True)
    d["_log_target"] = np.log(d[target_col])

    # define fold boundaries on a monthly grid
    months = pd.date_range(d["sale_date"].min(), d["sale_date"].max(), freq="MS")
    if len(months) < min_train_months + horizon_months * folds:
        # not enough data → reduce folds
        max_folds = max(1, (len(months) - min_train_months) // horizon_months)
        folds = min(folds, max_folds)
    if folds < 1:
        return [], pd.DataFrame()

    step = max(1, (len(months) - min_train_months) // (folds + 1))
    fold_results: list[FoldResult] = []
    oos_frames = []

    for k in range(folds):
        train_end_idx = min_train_months + step * k
        test_start_idx = train_end_idx
        test_end_idx = min(test_start_idx + horizon_months, len(months))
        if test_end_idx - test_start_idx < 1:
            break
        train_end = months[train_end_idx - 1] + pd.offsets.MonthEnd(0)
        test_start = months[test_start_idx]
        test_end = months[test_end_idx - 1] + pd.offsets.MonthEnd(0)

        train = d[d["sale_date"] <= train_end]
        test = d[(d["sale_date"] >= test_start) & (d["sale_date"] <= test_end)]
        if len(train) < 50 or len(test) < 5:
            continue

        pipe = build_family(family, numerical, categorical)
        try:
            pipe.fit(train[numerical + categorical], train["_log_target"])
        except Exception as e:
            print(f"  [backtest] {family} fit failed: {type(e).__name__}: {e}")
            continue

        train_pred_log = pipe.predict(train[numerical + categorical])
        resid = train["_log_target"].to_numpy() - train_pred_log
        smear = _smearing(resid)

        yhat_log = pipe.predict(test[numerical + categorical])
        yhat = np.exp(yhat_log) * smear
        ytrue = test[target_col].to_numpy()

        mae = mean_absolute_error(ytrue, yhat)
        rmse = float(np.sqrt(mean_squared_error(ytrue, yhat)))
        mape = float(np.mean(np.abs((ytrue - yhat) / ytrue)) * 100)

        fold_results.append(FoldResult(
            fold=k,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
            n_train=len(train),
            n_test=len(test),
            mae=float(mae),
            rmse=rmse,
            mape=mape,
            smearing=smear,
        ))
        oos_frames.append(pd.DataFrame({
            "sale_date": test["sale_date"].values,
            "generation": test["generation"].astype(str).values,
            "grade": test["grade"].astype(str).values,
            "storage_gb": test["storage_gb"].values,
            "customer_type": test["customer_type"].astype(str).values,
            "y_true": ytrue,
            "y_pred": yhat,
            "fold": k,
        }))

    oos = pd.concat(oos_frames, ignore_index=True) if oos_frames else pd.DataFrame()
    return fold_results, oos


def summary(folds: list[FoldResult]) -> dict:
    if not folds:
        return {"mae": float("inf"), "rmse": float("inf"), "mape": float("inf"), "n_folds": 0}
    return {
        "mae":  float(np.mean([f.mae for f in folds])),
        "rmse": float(np.mean([f.rmse for f in folds])),
        "mape": float(np.mean([f.mape for f in folds])),
        "n_folds": len(folds),
    }