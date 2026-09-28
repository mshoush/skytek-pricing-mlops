"""Optuna tuning for the v2 pipeline.

For every (population, channel) combination, runs two Optuna studies:
    - ridge    -> best alpha
    - catboost -> best {iterations, learning_rate, depth, l2_leaf_reg}

Writes `data/processed/v2/tuned_params.json` incrementally, so a crash or
Ctrl-C doesn't lose progress.

Checkpoint invalidation
-----------------------
The checkpoint is content-addressed: it stores a SHA-256 fingerprint of
the tuning inputs (features file, feature spec, model families, backtest
config). If any of those change, the entire checkpoint is invalidated and
every study re-runs. This prevents stale hyperparameters from silently
surviving a feature-engineering change.

Additionally, a study is only considered "done" when its result is a
non-empty dict of params. A failure records `None` — which is retried on
the next run rather than being treated as a completed study.

Force a clean re-run
--------------------
    TUNE_FORCE=1 uv run python -m pipelines.tune_v2
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from time import time

from src import config, storage
from src.features.spec import FULL_CATS, FULL_FEATURES, assert_v2
from src.models.tuning import tune_family

try:
    import mlflow
    HAS_MLFLOW = True
except Exception:
    HAS_MLFLOW = False


OUT_DIR  = Path("data/processed/v2")
OUT_FILE = OUT_DIR / "tuned_params.json"
FINGERPRINT_FILE = OUT_DIR / "tuned_params.fingerprint.json"


# ---------------------------------------------------------------------------
# Fingerprint — invalidate the checkpoint when tuning inputs change
# ---------------------------------------------------------------------------
def _hash_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tuning_fingerprint(features_path: Path) -> dict:
    """Return a dict of {source: hash-or-value} for every tuning input.

    Any change to any value in this dict invalidates the checkpoint.
    """
    project_root = Path(__file__).resolve().parents[1]
    return {
        "features_sha256": _hash_file(features_path),
        "spec_sha256":     _hash_file(project_root / "src/features/spec.py"),
        "families_sha256": _hash_file(project_root / "src/models/families.py"),
        "backtest_sha256": _hash_file(project_root / "src/models/backtest.py"),
        "tuning_sha256":   _hash_file(project_root / "src/models/tuning.py"),
        "horizon_months":  int(config.schema()["time"]["horizon_months"]),
        "min_train_months": int(config.pipeline()["training"]["backtest"]["min_train_months"]),
        "n_trials":        int(config.pipeline()["training"].get("tuning", {}).get("n_trials", 20)),
    }


def _fingerprint_matches(current: dict) -> bool:
    if not FINGERPRINT_FILE.exists():
        return False
    try:
        stored = json.loads(FINGERPRINT_FILE.read_text())
    except Exception:
        return False
    return stored == current


# ---------------------------------------------------------------------------
# Atomic checkpoint IO
# ---------------------------------------------------------------------------
def _load_state() -> dict:
    if not OUT_FILE.exists():
        return {}
    try:
        return json.loads(OUT_FILE.read_text())
    except Exception:
        print(f"[tune_v2] WARNING: {OUT_FILE} is corrupt — starting fresh")
        return {}


def _save_state(state: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2))
    os.replace(tmp, OUT_FILE)  # atomic


def _save_fingerprint(fp: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = FINGERPRINT_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(fp, indent=2))
    os.replace(tmp, FINGERPRINT_FILE)


# ---------------------------------------------------------------------------
# Checkpoint validity — what counts as "done"
# ---------------------------------------------------------------------------
def _is_done(entry: dict, key: str) -> bool:
    """A study is done only when it produced a non-empty dict of params."""
    v = entry.get(key)
    return isinstance(v, dict) and len(v) > 0


# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------
def _mlflow_configure():
    if not HAS_MLFLOW:
        return
    uri = os.environ.get("MLFLOW_TRACKING_URI") or "file:./mlruns"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("skytek_pricing_tuning")


def _log_study(pop_name, chan, family, best_params, study):
    if not HAS_MLFLOW:
        return
    parent_name = f"tune_{pop_name}_{chan}_{family}"
    with mlflow.start_run(run_name=parent_name):
        mlflow.log_params({
            "population": pop_name,
            "channel":    chan,
            "family":     family,
            "n_trials":   len(study.trials),
            "feature_spec": "v2",
            "n_features": len(FULL_FEATURES),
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


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def _population(df, spec):
    d = df
    if spec.get("gens"):
        d = d[d["generation"].astype(int).isin(spec["gens"])]
    if spec.get("grades"):
        d = d[d["grade"].astype(str).isin(spec["grades"])]
    return d


def _channel(df, chan):
    if chan == "Combined":
        return df
    return df[df["customer_type"].astype(str) == chan]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run() -> None:
    features    = list(FULL_FEATURES)
    categorical = list(FULL_CATS)
    assert_v2(features)

    features_path = storage.path("processed", "features.parquet")
    print(f"[tune_v2] feature spec: {len(features)} features "
          f"({len(features) - len(categorical)} numerical + "
          f"{len(categorical)} categorical)")

    # ---- fingerprint check --------------------------------------------
    fp_now = _tuning_fingerprint(features_path)
    forced = bool(os.environ.get("TUNE_FORCE"))

    if forced:
        print("[tune_v2] TUNE_FORCE=1 — invalidating checkpoint")
        state = {}
    elif not _fingerprint_matches(fp_now):
        print("[tune_v2] input fingerprint changed — invalidating checkpoint")
        for k, v in fp_now.items():
            print(f"           {k} = {v}")
        state = {}
    else:
        state = _load_state()
        print(f"[tune_v2] checkpoint valid ({len(state)} entries)")

    # ---- data ---------------------------------------------------------
    df = storage.read_parquet("processed", "features.parquet")
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"features.parquet is missing v2 features: {missing}. "
            f"Re-run the feature-engineering stage."
        )
    if "log_price" not in df.columns:
        df = df.copy()
        import numpy as np
        df["log_price"] = np.log1p(df["total_price"].clip(lower=0.0))

    # ---- config -------------------------------------------------------
    pc = config.pipeline()
    bt_cfg   = pc["training"]["backtest"]
    tune_cfg = pc["training"].get("tuning", {})
    n_trials = int(tune_cfg.get("n_trials", 20))
    populations = pc["training"]["populations"]
    channels    = pc["training"]["channels"]

    _mlflow_configure()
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

            # ---- ridge ------------------------------------------------
            if _is_done(entry, "ridge"):
                print(f"[tune_v2] [{done:2d}/{total}] {pop_name:8s}/{chan:9s}/ridge    "
                      f"cached")
            else:
                if entry.get("ridge") is None and "ridge" in entry:
                    print(f"[tune_v2] [{done:2d}/{total}] {pop_name:8s}/{chan:9s}/ridge    "
                          f"retrying (previous attempt failed)")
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

            # ---- catboost ---------------------------------------------
            if _is_done(entry, "catboost"):
                print(f"[tune_v2] [{done:2d}/{total}] {pop_name:8s}/{chan:9s}/catboost "
                      f"cached")
            else:
                if entry.get("catboost") is None and "catboost" in entry:
                    print(f"[tune_v2] [{done:2d}/{total}] {pop_name:8s}/{chan:9s}/catboost "
                          f"retrying (previous attempt failed)")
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

    # ---- persist fingerprint on success --------------------------------
    _save_fingerprint(fp_now)

    # ---- summary -------------------------------------------------------
    n_ridge_done = sum(1 for v in state.values() if _is_done(v, "ridge"))
    n_cb_done    = sum(1 for v in state.values() if _is_done(v, "catboost"))
    n_ridge_fail = sum(1 for v in state.values() if v.get("ridge") is None)
    n_cb_fail    = sum(1 for v in state.values() if v.get("catboost") is None)

    elapsed = time() - t0
    print()
    print(f"[tune_v2] done in {elapsed/60:.1f} min")
    print(f"[tune_v2] ridge:    {n_ridge_done} done, {n_ridge_fail} failed")
    print(f"[tune_v2] catboost: {n_cb_done} done, {n_cb_fail} failed")
    print(f"[tune_v2] checkpoint: {OUT_FILE}")
    print(f"[tune_v2] fingerprint: {FINGERPRINT_FILE}")


if __name__ == "__main__":
    run()