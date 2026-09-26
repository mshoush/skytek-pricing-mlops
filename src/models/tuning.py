"""Optuna + Hyperband tuning over the rolling backtest.

Ported from the notebook's §6 tuning section, adapted to the src.models
backtest API:

    tune_family(population_df, features, cats, family="ridge"|"catboost",
                n_trials=20, horizon=2, min_train_months=6)

Returns (best_params, study). The search space mirrors the notebook:

    ridge:    alpha ∈ [1e-3, 100] (log)
    catboost: iterations ∈ [100, 600] (step 50)
              learning_rate ∈ [0.01, 0.2] (log)
              depth ∈ [3, 8]
              l2_leaf_reg ∈ [1, 10] (log)

Hyperband prunes trials mid-run: the objective reports mean val-MAE after
each backtest origin, so a trial that's clearly worse than its peers gets
killed after a few origins instead of running all 20+ to completion.
"""
from __future__ import annotations

import numpy as np
import optuna
from optuna.pruners import HyperbandPruner

from src.models.backtest import get_backtest_origins, run_backtest_one_origin
from src.models.families import RANDOM_STATE, build_family_closure

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# Search spaces (mirror the notebook §6)
# ---------------------------------------------------------------------------
def suggest_ridge_params(trial: optuna.Trial) -> dict:
    return {"alpha": trial.suggest_float("alpha", 1e-3, 100.0, log=True)}


def suggest_catboost_params(trial: optuna.Trial) -> dict:
    return {
        "iterations":    trial.suggest_int("iterations", 100, 600, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "depth":         trial.suggest_int("depth", 3, 8),
        "l2_leaf_reg":   trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
    }


# ---------------------------------------------------------------------------
# Family → closure + suggested params
# ---------------------------------------------------------------------------
_FAMILY_MAP = {
    "ridge":    ("rolling_ridge", suggest_ridge_params),
    "catboost": ("rolling_catboost", suggest_catboost_params),
}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def tune_family(
    population_df,
    features: list[str],
    cats: list[str],
    family: str = "ridge",
    n_trials: int = 20,
    horizon: int = 2,
    min_train_months: int = 6,
    study_name: str | None = None,
    verbose: bool = False,
) -> tuple[dict, optuna.Study]:
    """Run Optuna tuning for one (population, family) over the rolling backtest.

    Returns (best_params, study). best_params is the argument dict to
    `build_family_closure(family_closure_name, best_params, features)`.
    """
    if family not in _FAMILY_MAP:
        raise ValueError(f"Unknown family '{family}' — use one of {list(_FAMILY_MAP)}")
    closure_name, suggest_fn = _FAMILY_MAP[family]

    df = population_df.copy()
    if "log_price" not in df.columns:
        df["log_price"] = np.log(df["total_price"].clip(lower=1.0))

    origins = get_backtest_origins(df, horizon=horizon, min_train_months=min_train_months)
    if not origins:
        raise RuntimeError(f"No backtest origins for {study_name}")

    if verbose:
        print(f"  [tune {study_name}] {len(origins)} origins, {n_trials} trials")

    def objective(trial: optuna.Trial) -> float:
        params = suggest_fn(trial)
        fit_fn = build_family_closure(closure_name, params, features)

        running: list[float] = []
        for i, origin in enumerate(origins):
            m = run_backtest_one_origin(
                fit_fn, df, features, cats, origin,
                horizon=horizon, min_val_rows=5, min_train_rows=30,
            )
            if m is None:
                continue
            running.append(float(m["MAE_eur"]))
            trial.report(float(np.mean(running)), step=i)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if not running:
            raise optuna.TrialPruned()
        return float(np.mean(running))

    study = optuna.create_study(
        direction="minimize",
        pruner=HyperbandPruner(),
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        study_name=study_name,
    )

    # silence optuna's per-trial logging
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    if verbose:
        print(f"  [tune {study_name}] best MAE={study.best_value:.2f} "
              f"params={study.best_params}")

    return study.best_params, study
