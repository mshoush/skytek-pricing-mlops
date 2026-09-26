"""Train all (population x channel x closure-family) models via the
research methodology, log to MLflow, and persist bundles + evidence.

Writes to parallel v2 locations so the v1 pipeline keeps working:

    models/store_v2/<pop>__<chan>__<family>.joblib     bundle (see api.predictor)
    data/processed/v2/backtest_evidence.csv            cell x model roll-up
    data/processed/v2/backtest_evidence_by_model.csv   family roll-up
    data/processed/v2/backtest_oos.parquet             per-row OOS
"""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config, paths, storage
from src.models.backtest import run_backtest, summarise_backtest
from src.models.families import build_family_closure

try:
    import mlflow
    HAS_MLFLOW = True
except Exception:
    HAS_MLFLOW = False


def _ensure_experiments():
    """Idempotently create the three Skytek MLflow experiments.

    Runs at task start so a wiped MLflow DB never breaks the pipeline.
    Uses get-or-create on *names*, never cached IDs, so it survives any
    Postgres volume reset.
    """
    from mlflow.tracking import MlflowClient
    client = MlflowClient()
    for name in ("skytek_pricing", "skytek_pricing_tuning", "skytek_pricing_v2"):
        exp = client.get_experiment_by_name(name)
        if exp is None:
            client.create_experiment(name)
        elif exp.lifecycle_stage == "deleted":
            client.restore_experiment(exp.experiment_id)


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = Path(os.environ.get("MODELS_DIR", _PROJECT_ROOT / "models"))
STORE_V2 = paths.model_store()


def _load_tuned_params() -> dict:
    fp = Path("data/processed/v2/tuned_params.json")
    if not fp.exists():
        return {}
    try:
        return json.loads(fp.read_text())
    except Exception:
        return {}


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


def _make_bundle(fam_name, params, sink, smear, n_train, metrics):
    if "cat_features" in sink and "cat_cols" not in sink:
        sink["cat_cols"] = sink["cat_features"]
    return {
        "family":          sink.get("family", fam_name),
        "closure":         fam_name,
        "params":          params,
        "model":           sink.get("model"),
        "encoder":         sink.get("encoder"),
        "feature_columns": sink.get("feature_columns", []),
        "num_cols":        sink.get("num_cols"),
        "cat_cols":        sink.get("cat_cols"),
        "smearing":        float(smear),
        "trained_at":      datetime.now(UTC).isoformat(),
        "n_train":         int(n_train),
        "metrics":         metrics,
    }


def run() -> None:
    tuned_params = _load_tuned_params()
    if tuned_params:
        print(f"[train_v2] loaded tuned params for {len(tuned_params)} "
              f"(population, channel) combos")

    df = storage.read_parquet("processed", "features.parquet")
    if "log_price" not in df.columns:
        df = df.copy()
        df["log_price"] = np.log(df["total_price"].clip(lower=1.0))

    schema = config.schema()["features"]
    numerical = (schema.get("numerical", [])
                 + schema.get("temporal", [])
                 + schema.get("rolling", []))
    categorical = schema["categorical"]
    features = numerical + categorical

    pc = config.pipeline()
    bt_cfg = pc["training"]["backtest"]
    populations = pc["training"]["populations"]
    channels = pc["training"]["channels"]
    closure_families = config.models()["closure_families"]

    STORE_V2.mkdir(parents=True, exist_ok=True)
    out_dir = Path("data/processed/v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    if HAS_MLFLOW:
        uri = os.environ.get("MLFLOW_TRACKING_URI") or f"file:{_PROJECT_ROOT / 'mlruns'}"
        mlflow.set_tracking_uri(uri)
        _ensure_experiments()
        mlflow.set_experiment("skytek_pricing_v2")

    print(f"[train_v2] features={len(features)} families={len(closure_families)}")

    evidence_rows = []
    oos_frames = []

    for pop_name, pop_spec in populations.items():
        pop_df = _population(df, pop_spec)
        if len(pop_df) < 100:
            print(f"[train_v2] skip {pop_name} (only {len(pop_df)} rows)")
            continue

        for chan in channels:
            chan_df = _channel(pop_df, chan)
            if len(chan_df) < 50:
                continue

            for fam_name, fam_spec in closure_families.items():
                closure_name = fam_spec["closure"]
                params = dict(fam_spec.get("params", {}))

                tuned = tuned_params.get(f"{pop_name}|{chan}", {})
                if fam_name == "rolling_ridge" and tuned.get("ridge"):
                    params.update(tuned["ridge"])
                elif (fam_name in ("rolling_catboost_tuned", "rolling_catboost_mono")
                      and tuned.get("catboost")):
                    cb = {k: v for k, v in tuned["catboost"].items()
                          if k in ("iterations", "learning_rate", "depth", "l2_leaf_reg")}
                    params.update(cb)

                try:
                    fit_predict_fn = build_family_closure(closure_name, params, features)
                except KeyError as e:
                    print(f"[train_v2] {pop_name}/{chan}/{fam_name}: {e}")
                    continue

                bt, oos = run_backtest(
                    fit_predict_fn, chan_df, features, categorical,
                    horizon=bt_cfg["horizon_months"],
                    min_train_months=bt_cfg["min_train_months"],
                )
                if bt.empty:
                    print(f"[train_v2] {pop_name}/{chan}/{fam_name}: no folds")
                    continue

                sm = summarise_backtest(bt)
                print(f"[train_v2] {pop_name}/{chan}/{fam_name}: "
                      f"mae={sm['mean_val_MAE_eur']:.2f} "
                      f"mape={sm['mean_val_MAPE_pct']:.2f}% "
                      f"gap={sm['mean_overfit_gap_pct']:.1f}% "
                      f"n={sm['n_origins']}")

                evidence_rows.append({
                    "population": pop_name,
                    "channel":    chan,
                    "family":     fam_name,
                    "mae":        sm["mean_val_MAE_eur"],
                    "rmse":       sm["std_val_MAE_eur"],
                    "mape":       sm["mean_val_MAPE_pct"],
                    "n_folds":    sm["n_origins"],
                })

                if not oos.empty:
                    oos_frames.append(oos.assign(
                        population=pop_name, channel=chan, family=fam_name,
                    ))

                sink: dict = {}
                try:
                    train_pred_log, _ = fit_predict_fn(
                        chan_df, chan_df, features, categorical, model_sink=sink,
                    )
                except Exception as e:
                    print(f"[train_v2] {pop_name}/{chan}/{fam_name}: final fit failed: {e}")
                    continue

                resid = chan_df["log_price"].values - train_pred_log
                smear = float(np.mean(np.exp(resid)))

                bundle = _make_bundle(
                    fam_name, params, sink, smear, len(chan_df),
                    metrics={
                        "mae":         sm["mean_val_MAE_eur"],
                        "mape":        sm["mean_val_MAPE_pct"],
                        "n_origins":   sm["n_origins"],
                        "overfit_gap": sm["mean_overfit_gap_pct"],
                    },
                )
                joblib.dump(bundle, STORE_V2 / f"{pop_name}__{chan}__{fam_name}.joblib")

                if HAS_MLFLOW:
                    with mlflow.start_run(run_name=f"v2_{pop_name}_{chan}_{fam_name}"):
                        mlflow.log_params({
                            "population": pop_name, "channel": chan,
                            "family": fam_name, "closure": closure_name,
                        })
                        mlflow.log_metrics({
                            "mae":     sm["mean_val_MAE_eur"],
                            "mape":    sm["mean_val_MAPE_pct"],
                            "overfit": sm["mean_overfit_gap_pct"],
                        })

    per_model = pd.DataFrame(evidence_rows)
    per_model.to_csv(out_dir / "backtest_evidence_by_model.csv", index=False)

    if not oos_frames:
        print("[train_v2] no OOS rows; nothing to write")
        return

    oos_all = pd.concat(oos_frames, ignore_index=True)
    oos_all.to_parquet(out_dir / "backtest_oos.parquet", index=False)

    oos_all = oos_all.assign(
        _abs_err=(oos_all.y_true - oos_all.y_pred).abs(),
        _sq_err =(oos_all.y_true - oos_all.y_pred) ** 2,
        _ape    =(oos_all.y_true - oos_all.y_pred).abs() / oos_all.y_true.clip(lower=1.0),
    )
    cell_keys = ["generation", "grade", "storage_gb", "customer_type"]
    model_keys = ["population", "channel", "family"]
    cell_evidence = (
        oos_all
        .groupby(cell_keys + model_keys, dropna=False, observed=True)
        .agg(
            mae   = ("_abs_err", "mean"),
            rmse  = ("_sq_err", lambda s: float(np.sqrt(s.mean()))),
            mape  = ("_ape", lambda s: float(s.mean() * 100.0)),
            n_obs = ("_abs_err", "size"),
        )
        .reset_index()
    )
    cell_evidence.to_csv(out_dir / "backtest_evidence.csv", index=False)
    print(f"[train_v2] done: {len(per_model)} model combos, "
          f"{len(cell_evidence):,} cell x model rows")
    print("[train_v2] artifacts under models/store_v2/ and data/processed/v2/")


if __name__ == "__main__":
    run()
