"""Rolling-origin backtest for closure-based model families.

For each monthly origin T: train on all rows with sale_date <= T, hold out
[T + horizon, T + horizon + 1) months, and score. Targets are log-prices;
predictions are converted back to EUR with `np.exp` (the target is
`log(total_price)`, not `log1p`).

Two entry points:

    run_backtest(fit_predict_fn, population, features, cats, ...)
        -> (backtest_df, oos_df)

    summarise_backtest(backtest_df) -> dict

`fit_predict_fn` has the signature every closure from
`src.models.families` provides:

    fit_predict_fn(train_df, val_df, features, cats, model_sink=None)
        -> (train_pred_log, val_pred_log)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


# -------------------------------------------------------------------------
# Metrics in EUR space (back-transformed from log)
# -------------------------------------------------------------------------
def metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict:
    """MAE / RMSE / MAPE / bias, all in EUR space.

    The log target is `log(total_price)`, so the inverse transform is
    `np.exp`, not `np.expm1`.
    """
    y_true = np.exp(np.asarray(y_true_log, dtype=float))
    y_pred = np.exp(np.asarray(y_pred_log, dtype=float))
    err = y_pred - y_true
    return {
        "MAE_eur":  float(mean_absolute_error(y_true, y_pred)),
        "RMSE_eur": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE_pct": float(np.mean(np.abs(err) / np.clip(y_true, 1.0, None)) * 100),
        "bias_pct": float(np.mean(err / np.clip(y_true, 1.0, None)) * 100),
        "n":        int(len(y_true)),
    }


# -------------------------------------------------------------------------
# Backtest origin grid
# -------------------------------------------------------------------------
def get_backtest_origins(df: pd.DataFrame, horizon: int,
                          min_train_months: int = 6) -> list:
    """Monthly origins with enough history to train and enough future to score."""
    if df.empty:
        return []
    min_date, max_date = df.sale_date.min(), df.sale_date.max()
    earliest = (min_date + pd.DateOffset(months=min_train_months)) \
                  .to_period("M").to_timestamp("M")
    latest = (max_date - pd.DateOffset(months=horizon)) \
                .to_period("M").to_timestamp("M")
    if latest < earliest:
        return []
    return list(pd.date_range(earliest, latest, freq="MS"))


# -------------------------------------------------------------------------
# Main harness
# -------------------------------------------------------------------------
def run_backtest(
    fit_predict_fn,
    population: pd.DataFrame,
    features: list[str],
    cats: list[str],
    horizon: int = 2,
    min_train_months: int = 6,
    min_val_rows: int = 5,
    min_train_rows: int = 30,
    return_predictions: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rolling-origin backtest for one (population, channel, family) slice.

    Returns
    -------
    bt_df : pd.DataFrame
        One row per origin. Columns: origin, target_month,
        train_MAE_eur, val_MAE_eur, val_MAPE_pct, val_bias_pct,
        n_train, n_val, overfit_gap_pct.
    oos_df : pd.DataFrame
        Out-of-sample predictions, one row per validation observation.
        Columns: sale_date, generation, grade, storage_gb, customer_type,
        total_price, origin, y_true, y_pred. Empty if no origins scored.
    """
    df = population.copy()
    df = df.sort_values("sale_date").reset_index(drop=True)

    if "log_price" not in df.columns:
        df["log_price"] = np.log(df["total_price"].clip(lower=1.0))

    origins = get_backtest_origins(df, horizon, min_train_months)
    if not origins:
        return pd.DataFrame(), pd.DataFrame()

    needed = features + ["log_price"]
    rows = []
    preds = []

    for origin in origins:
        origin = pd.Timestamp(origin)
        target_start = (origin + pd.DateOffset(months=horizon)) \
                          .to_period("M").to_timestamp()
        target_end = target_start + pd.offsets.MonthEnd(0)

        train_df = df[df.sale_date <= origin].dropna(subset=needed)
        val_df = df[(df.sale_date >= target_start) & (df.sale_date <= target_end)] \
                    .dropna(subset=needed)

        if len(train_df) < min_train_rows or len(val_df) < min_val_rows:
            continue

        try:
            train_pred_log, val_pred_log = fit_predict_fn(
                train_df, val_df, features, cats
            )
        except Exception as e:
            print(f"[backtest] origin={origin.date()} skipped: {type(e).__name__}: {e}")
            continue

        m_train = metrics(train_df.log_price.values, train_pred_log)
        m_val = metrics(val_df.log_price.values, val_pred_log)

        rows.append({
            "origin": origin,
            "target_month": target_start,
            "train_MAE_eur": m_train["MAE_eur"],
            "val_MAE_eur": m_val["MAE_eur"],
            "val_MAPE_pct": m_val["MAPE_pct"],
            "val_bias_pct": m_val["bias_pct"],
            "n_train": m_train["n"],
            "n_val": m_val["n"],
            "overfit_gap_pct": (
                (m_val["MAE_eur"] - m_train["MAE_eur"])
                / max(m_train["MAE_eur"], 1e-6) * 100
            ),
        })

        if return_predictions:
            block = val_df[[
                "sale_date", "generation", "grade", "storage_gb",
                "customer_type", "total_price",
            ]].copy()
            block["origin"] = origin
            block["y_true"] = np.exp(val_df.log_price.values)
            block["y_pred"] = np.exp(np.asarray(val_pred_log, dtype=float))
            preds.append(block)

    bt_df = pd.DataFrame(rows)
    if return_predictions:
        pred_df = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
        return bt_df, pred_df
    return bt_df, pd.DataFrame()



# -------------------------------------------------------------------------
# Single-origin backtest (used by the Optuna tuner for per-step pruning)
# -------------------------------------------------------------------------
def run_backtest_one_origin(
    fit_predict_fn,
    population: pd.DataFrame,
    features: list[str],
    cats: list[str],
    origin,
    horizon: int = 2,
    min_val_rows: int = 5,
    min_train_rows: int = 30,
) -> dict | None:
    """Run one fold of the rolling backtest.

    Returns the metrics dict for the val window, or None if the fold doesn't
    have enough data. Used by `tune_family` so Hyperband can prune mid-run.
    """
    origin = pd.Timestamp(origin)
    target_start = (origin + pd.DateOffset(months=horizon)) \
                      .to_period("M").to_timestamp()
    target_end = target_start + pd.offsets.MonthEnd(0)

    if "log_price" not in population.columns:
        population = population.copy()
        population["log_price"] = np.log(population["total_price"].clip(lower=1.0))

    needed = features + ["log_price"]
    train = population[population.sale_date <= origin].dropna(subset=needed)
    val = population[(population.sale_date >= target_start)
                     & (population.sale_date <= target_end)].dropna(subset=needed)

    if len(train) < min_train_rows or len(val) < min_val_rows:
        return None

    try:
        _, val_pred_log = fit_predict_fn(train, val, features, cats)
    except Exception:
        return None

    return metrics(val.log_price.values, val_pred_log)

# -------------------------------------------------------------------------
# Roll-up over origins
# -------------------------------------------------------------------------
def summarise_backtest(bt: pd.DataFrame) -> dict:
    if bt.empty:
        return {
            "mean_val_MAE_eur": float("nan"),
            "std_val_MAE_eur": float("nan"),
            "mean_val_MAPE_pct": float("nan"),
            "mean_bias_pct": float("nan"),
            "mean_overfit_gap_pct": float("nan"),
            "n_origins": 0,
        }
    return {
        "mean_val_MAE_eur":     float(bt.val_MAE_eur.mean()),
        "std_val_MAE_eur":      float(bt.val_MAE_eur.std()),
        "mean_val_MAPE_pct":    float(bt.val_MAPE_pct.mean()),
        "mean_bias_pct":        float(bt.val_bias_pct.mean()),
        "mean_overfit_gap_pct": float(bt.overfit_gap_pct.mean()),
        "n_origins":            int(len(bt)),
    }
