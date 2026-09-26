"""Optuna tuning for the v2 pipeline.

For every (population, channel) combination, runs two Optuna studies:
    - ridge    -> best alpha
    - catboost -> best {iterations, learning_rate, depth, l2_leaf_reg}

Writes `data/processed/v2/tuned_params.json` incrementally, so a crash or
Ctrl-C doesn't lose progress. Rerunning skips combinations already present.

Consumed by `pipelines/train_v2.py` -- the `rolling_catboost_tuned` family
and `rolling_catboost_mono` both read the tuned CatBoost params for the
matching (population, channel).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from time import time

import pandas as pd

from src import config, storage
from src.models.tuning import tune_family

try:
    import mlflow
    HAS_MLFLOW = True
except Exception:
    HAS_MLFLOW = False


OUT_DIR = Path("data/processed/v2")
OUT_FILE = OUT_DIR / "tuned_params.json"


def _mlflow_configure():
    if not HAS_MLFLOW:
        return
    uri = os.environ.get("MLFLOW_TRACKING_URI") or "file:./mlruns"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("skytek_pricing_tuning")


def _log_study(pop_name, chan, family, best_params, study):
    """Log one tuning study to MLflow: one parent run, one child per trial."""
    if not HAS_MLFLOW:
        return
    parent_name = f"tune_{pop_name}_{chan}_{family}"
    with mlflow.start_run(run_name=parent_name):
        mlflow.log_params({
            "population": pop_name,
            "channel":    chan,
            "family":     family,
            "n_trials":   len(study.trials),
        })
        mlflow.log_metric("best_value", float(study.best_value))
        mlflow.log_dict(best_params, "best_params.json")
        for k, v in best_params.items():
            try:
                mlflow.log_param(f"best_{k}", v)
            except Exception:
                mlflow.log_param(f"best_{k}", str(v))

        for t in study.trials:
            if t.state.name != "COMPLETE":
                continue
            with mlflow.start_run(run_name=f"trial_{t.number}", nested=True):
                mlflow.log_params(t.params)
                mlflow.log_metric("value", float(t.value))


def _population(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    d = df
    if spec.get("gens"):
        d = d[d["generation"].astype(int).isin(spec["gens"])]
    if spec.get("grades"):
        d = d[d["grade"].astype(str).isin(spec["grades"])]
    return d


def _channel(df: pd.DataFrame, chan: str) -> pd.DataFrame:
    if chan == "Combined":
        return df
    return df[df["customer_type"].astype(str) == chan]


def _load_state() -> dict:
    if OUT_FILE.exists():
        try:
            return json.loads(OUT_FILE.read_text())
        except Exception:
            return {}
    return {}


def _save_state(state: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(state, indent=2))


def run() -> None:
    df = storage.read_parquet("processed", "features.parquet")
    if "log_price" not in df.columns:
        df = df.copy()
        import numpy as np
        df["log_price"] = np.log(df["total_price"].clip(lower=1.0))

    schema = config.schema()["features"]
    numerical = (schema.get("numerical", [])
                 + schema.get("temporal", [])
                 + schema.get("rolling", []))
    categorical = schema["categorical"]
    features = numerical + categorical

    pc = config.pipeline()
    bt_cfg = pc["training"]["backtest"]
    tune_cfg = pc["training"].get("tuning", {})
    n_trials = int(tune_cfg.get("n_trials", 20))

    populations = pc["training"]["populations"]
    channels = pc["training"]["channels"]

    _mlflow_configure()
    state = _load_state()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    total = len(populations) * len(channels)
    done = 0
    t0 = time()

    print(f"[tune_v2] {total} (population, channel) combinations x 2 families x "
          f"{n_trials} trials each")
    print(f"[tune_v2] checkpoint file: {OUT_FILE}")
    print()

    for pop_name, pop_spec in populations.items():
        pop_df = _population(df, pop_spec)
        if len(pop_df) < 100:
            print(f"[tune_v2] skip {pop_name} (only {len(pop_df)} rows)")
            continue

        for chan in channels:
            done += 1
            chan_df = _channel(pop_df, chan)
            if len(chan_df) < 50:
                print(f"[tune_v2] skip {pop_name}/{chan} (only {len(chan_df)} rows)")
                continue

            key = f"{pop_name}|{chan}"
            entry = state.get(key, {})

            if "ridge" not in entry:
                t = time()
                try:
                    best, study = tune_family(
                        chan_df, features, categorical,
                        family="ridge", n_trials=n_trials,
                        horizon=bt_cfg["horizon_months"],
                        min_train_months=bt_cfg["min_train_months"],
                        study_name=f"ridge_{pop_name}_{chan}",
                        verbose=False,
                    )
                    entry["ridge"] = best
                    _log_study(pop_name, chan, "ridge", best, study)
                    print(f"[tune_v2] [{done:2d}/{total}] {pop_name:8s}/{chan:9s}/ridge    "
                          f"best={best}  ({time()-t:.1f}s)")
                except Exception as e:
                    print(f"[tune_v2] [{done:2d}/{total}] {pop_name:8s}/{chan:9s}/ridge    "
                          f"FAILED: {e}")
                    entry["ridge"] = None
                state[key] = entry
                _save_state(state)

            if "catboost" not in entry:
                t = time()
                try:
                    best, study = tune_family(
                        chan_df, features, categorical,
                        family="catboost", n_trials=n_trials,
                        horizon=bt_cfg["horizon_months"],
                        min_train_months=bt_cfg["min_train_months"],
                        study_name=f"catboost_{pop_name}_{chan}",
                        verbose=False,
                    )
                    entry["catboost"] = best
                    _log_study(pop_name, chan, "catboost", best, study)
                    print(f"[tune_v2] [{done:2d}/{total}] {pop_name:8s}/{chan:9s}/catboost "
                          f"best={best}  ({time()-t:.1f}s)")
                except Exception as e:
                    print(f"[tune_v2] [{done:2d}/{total}] {pop_name:8s}/{chan:9s}/catboost "
                          f"FAILED: {e}")
                    entry["catboost"] = None
                state[key] = entry
                _save_state(state)

    elapsed = time() - t0
    print()
    print(f"[tune_v2] done in {elapsed/60:.1f} min")
    print(f"[tune_v2] {len(state)} checkpoints written to {OUT_FILE}")


if __name__ == "__main__":
    run()
