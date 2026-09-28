"""Train all (population × channel × family) models, log to MLflow,
and persist the backtest evidence for the routing selector."""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config, storage
from src.models.families import available_families, build_family
from src.routing.backtest import run_backtest, summary

try:
    import mlflow
    import mlflow.sklearn
    HAS_MLFLOW = True
except Exception:  # pragma: no cover
    HAS_MLFLOW = False


# Project root = parent of this file's parent directory.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELS_DIR = Path(os.environ.get("MODELS_DIR", _PROJECT_ROOT / "models"))
MLRUNS_DIR = Path(os.environ.get("MLRUNS_DIR", _PROJECT_ROOT / "mlruns"))


def _population(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    d = df
    if spec.get("gens"):
        d = d[d["generation"].astype(int).isin(spec["gens"])]
    if spec.get("grades"):
        d = d[d["grade"].astype(str).isin(spec["grades"])]
    return d


def _final_fit(df: pd.DataFrame, population: str, channel: str, family: str,
               numerical: list[str], categorical: list[str]) -> tuple[object, float]:
    pipe = build_family(family, numerical, categorical)
    d = df.copy()
    d["_log_target"] = np.log(d["total_price"])
    pipe.fit(d[numerical + categorical], d["_log_target"])
    train_pred_log = pipe.predict(d[numerical + categorical])
    resid = d["_log_target"].to_numpy() - train_pred_log
    smear = float(np.mean(np.exp(resid)))
    return pipe, smear


def _configure_mlflow() -> None:
    """Point MLflow at a project-relative, absolute-resolved file store.

    The env var (if set) wins. Otherwise we use `<project_root>/mlruns`. We
    always resolve to an absolute path and emit the `file:` scheme with a
    single slash so that `./mlruns` is not mis-parsed as the *host* part of
    a `file://` URI (which silently turns the store into `/mlruns`).
    """
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if uri is None:
        MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
        uri = f"file:{MLRUNS_DIR}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("skytek_pricing")


def run() -> None:
    cfg = config.pipeline()
    engine = cfg.get("training", {}).get("engine", "legacy")
    if engine == "closure":
        from pipelines.train_v2 import run as run_v2
        print("[train] dispatching to v2 (closure engine)")
        return run_v2()

    df = storage.read_parquet("processed", "features.parquet")
    schema = config.schema()["features"]
    numerical = schema["numerical"] + schema.get("temporal", []) + schema.get("rolling", [])
    categorical = schema["categorical"]

    for _name, _lst in [("numerical", numerical), ("categorical", categorical)]:
        _dups = sorted({c for c in _lst if _lst.count(c) > 1})
        if _dups:
            raise ValueError(f"duplicate {_name} features in schema: {_dups}")
    
    cfg = config.pipeline()
    bt = cfg["training"]["backtest"]

    families = available_families()
    populations = cfg["training"]["populations"]
    channels = cfg["training"]["channels"]

    MODELS_DIR.mkdir(exist_ok=True, parents=True)
    store = MODELS_DIR / "store"
    store.mkdir(exist_ok=True, parents=True)

    if HAS_MLFLOW:
        _configure_mlflow()

    evidence_rows = []
    oos_frames = []

    for pop_name, pop_spec in populations.items():
        pop_df = _population(df, pop_spec)
        if len(pop_df) < 100:
            print(f"[train] skip {pop_name} (only {len(pop_df)} rows)")
            continue
        for chan in channels:
            for fam in families:
                # backtest
                folds, oos = run_backtest(
                    pop_df, pop_spec, chan, fam,
                    numerical=numerical, categorical=categorical,
                    folds=bt["folds"], horizon_months=bt["horizon_months"],
                    min_train_months=bt["min_train_months"],
                )
                sm = summary(folds)
                if sm["n_folds"] == 0:
                    continue

                print(f"[train] {pop_name}/{chan}/{fam}: mae={sm['mae']:.2f} "
                      f"rmse={sm['rmse']:.2f} mape={sm['mape']:.2f}% n_folds={sm['n_folds']}")

                evidence_rows.append({
                    "population": pop_name, "channel": chan, "family": fam,
                    "mae": sm["mae"], "rmse": sm["rmse"], "mape": sm["mape"],
                    "n_folds": sm["n_folds"],
                })
                if not oos.empty:
                    oos_frames.append(oos.assign(population=pop_name, channel=chan, family=fam))
                    oos_frames.append(oos)

                if HAS_MLFLOW:
                    with mlflow.start_run(run_name=f"{pop_name}_{chan}_{fam}"):
                        mlflow.log_params({"population": pop_name, "channel": chan, "family": fam})
                        mlflow.log_metrics({"mae": sm["mae"], "rmse": sm["rmse"], "mape": sm["mape"]})

                # final fit and persist
                model, smear = _final_fit(pop_df, pop_name, chan, fam, numerical, categorical)
                joblib.dump(
                    {"model": model, "smearing": smear,
                     "population": pop_name, "channel": chan, "family": fam,
                     "numerical": numerical, "categorical": categorical},
                    store / f"{pop_name}__{chan}__{fam}.joblib",
                )

    # evidence = pd.DataFrame(evidence_rows)
    # storage.write_csv(evidence, "processed", "backtest_evidence.csv")
    # if oos_frames:
    #     oos_all = pd.concat(oos_frames, ignore_index=True)
    #     storage.write_parquet(oos_all, "processed", "backtest_oos.parquet")
    # print(f"[train] done: {len(evidence)} population/channel/family combinations")
    
    
    
    # --- per-model summary (reference / leaderboard) ----------------------
    per_model = pd.DataFrame(evidence_rows)
    storage.write_csv(per_model, "processed", "backtest_evidence_by_model.csv")

    if not oos_frames:
        print("[train] done: no OOS rows; routing table cannot be built")
        return

    # --- per-row OOS with model identity ----------------------------------
    oos_all = pd.concat(oos_frames, ignore_index=True)
    storage.write_parquet(oos_all, "processed", "backtest_oos.parquet")

    # --- per-cell evidence: this is what `route.run()` consumes ----------
    oos_all = oos_all.assign(
        _abs_err=(oos_all.y_true - oos_all.y_pred).abs(),
        _sq_err =(oos_all.y_true - oos_all.y_pred) ** 2,
        _ape    =(oos_all.y_true - oos_all.y_pred).abs() / oos_all.y_true,
    )
    cell_keys  = ["generation", "grade", "storage_gb", "customer_type"]
    model_keys = ["population", "channel", "family"]
    cell_evidence = (
        oos_all
        .groupby(cell_keys + model_keys, dropna=False, observed=True)
        .agg(
            mae   = ("_abs_err", "mean"),
            rmse  = ("_sq_err", lambda s: float(np.sqrt(s.mean()))),
            mape  = ("_ape",    lambda s: float(s.mean() * 100.0)),
            n_obs = ("_abs_err", "size"),
        )
        .reset_index()
    )
    storage.write_csv(cell_evidence, "processed", "backtest_evidence.csv")
    print(f"[train] done: {len(per_model)} model combos, "
          f"{len(cell_evidence):,} cell × model rows")
    

if __name__ == "__main__":
    run()