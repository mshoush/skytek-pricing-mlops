"""Regenerate backtest evidence with model identity attached.

Run this once to repair `data/processed/backtest_oos.parquet` after the
identity columns were dropped by an older `train.py`. It re-runs ONLY the
backtest loop (no final fit, no MLflow, no joblib) and writes two artifacts:

  - data/processed/backtest_oos.parquet       (per-row OOS, WITH identity)
  - data/processed/backtest_evidence.csv      (per-cell MAE, ready for routing)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, storage
from src.models.families import available_families
from src.routing.backtest import run_backtest, summary

CELL_KEYS = ["generation", "grade", "storage_gb", "customer_type"]
MODEL_KEYS = ["population", "channel", "family"]


def _population(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    d = df
    if spec.get("gens"):
        d = d[d["generation"].astype(int).isin(spec["gens"])]
    if spec.get("grades"):
        d = d[d["grade"].astype(str).isin(spec["grades"])]
    return d


def main() -> None:
    df = storage.read_parquet("processed", "features.parquet")

    schema = config.schema()["features"]
    numerical = schema["numerical"] + schema.get("rolling", [])
    categorical = schema["categorical"]

    cfg = config.pipeline()
    bt = cfg["training"]["backtest"]
    populations = cfg["training"]["populations"]
    channels = cfg["training"]["channels"]
    families = available_families()

    oos_frames: list[pd.DataFrame] = []
    per_model_rows: list[dict] = []

    for pop_name, pop_spec in populations.items():
        pop_df = _population(df, pop_spec)
        if len(pop_df) < 100:
            print(f"[rebuild] skip {pop_name} (only {len(pop_df)} rows)")
            continue

        for chan in channels:
            for fam in families:
                folds, oos = run_backtest(
                    pop_df, pop_spec, chan, fam,
                    numerical=numerical, categorical=categorical,
                    folds=bt["folds"], horizon_months=bt["horizon_months"],
                    min_train_months=bt["min_train_months"],
                )
                sm = summary(folds)
                if sm["n_folds"] == 0:
                    continue

                print(f"[rebuild] {pop_name}/{chan}/{fam}: "
                      f"mae={sm['mae']:.2f} n_folds={sm['n_folds']}")

                per_model_rows.append({
                    "population": pop_name, "channel": chan, "family": fam,
                    "mae": sm["mae"], "rmse": sm["rmse"],
                    "mape": sm["mape"], "n_folds": sm["n_folds"],
                })

                if not oos.empty:
                    oos = oos.assign(
                        population=pop_name, channel=chan, family=fam,
                    )
                    oos_frames.append(oos)

    # --- write per-row OOS with identity ---------------------------------
    oos_all = pd.concat(oos_frames, ignore_index=True)
    storage.write_parquet(oos_all, "processed", "backtest_oos.parquet")
    print(f"[rebuild] backtest_oos.parquet  {len(oos_all):,} rows, "
          f"cols={oos_all.columns.tolist()}")

    # --- write per-model summary (same schema as before, for reference) --
    per_model = pd.DataFrame(per_model_rows)
    storage.write_csv(per_model, "processed", "backtest_evidence_by_model.csv")
    print(f"[rebuild] backtest_evidence_by_model.csv  {len(per_model)} rows")

    # --- write per-CELL evidence (this is what the selector needs) -------
    # Group per-row OOS by (cell × model) and take MAE.
    oos_all["_abs_err"] = (oos_all["y_true"] - oos_all["y_pred"]).abs()
    oos_all["_sq_err"]  = (oos_all["y_true"] - oos_all["y_pred"]) ** 2
    oos_all["_ape"]     = (oos_all["y_true"] - oos_all["y_pred"]).abs() / oos_all["y_true"]

    cell_stats = (
        oos_all
        .groupby(CELL_KEYS + MODEL_KEYS, dropna=False, observed=True)
        .agg(
            mae   = ("_abs_err", "mean"),
            rmse  = ("_sq_err", lambda s: float(np.sqrt(s.mean()))),
            mape  = ("_ape",    lambda s: float(s.mean() * 100.0)),
            n_obs = ("_abs_err", "size"),
        )
        .reset_index()
    )
    storage.write_csv(cell_stats, "processed", "backtest_evidence.csv")
    print(f"[rebuild] backtest_evidence.csv  {len(cell_stats):,} rows "
          f"(cell × model combinations)")


if __name__ == "__main__":
    main()