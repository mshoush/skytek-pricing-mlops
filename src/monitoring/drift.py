"""Four drift signals: data, prediction, concept, quality."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import config


@dataclass
class DriftResult:
    signal: str
    severity: str   # ok / warning / critical
    metric: float
    detail: str


def _severity(value: float, warn: float, crit: float) -> str:
    if value >= crit:
        return "critical"
    if value >= warn:
        return "warning"
    return "ok"


def data_drift(reference: pd.DataFrame, current: pd.DataFrame, features: list[str]) -> DriftResult:
    thresholds = config.drift()["data"]
    worst = 0.0
    worst_feat = ""
    for f in features:
        if f not in reference.columns or f not in current.columns:
            continue
        a = reference[f].dropna().astype(float)
        b = current[f].dropna().astype(float)
        if len(a) < 5 or len(b) < 5:
            continue
        score = float(ks_2samp(a, b).statistic)
        if score > worst:
            worst = score
            worst_feat = f
    return DriftResult("data", _severity(worst, thresholds["warning"], thresholds["critical"]),
                       worst, f"worst={worst_feat}")


def prediction_drift(ref_pred: np.ndarray, cur_pred: np.ndarray) -> DriftResult:
    t = config.drift()["prediction"]
    if len(ref_pred) < 5 or len(cur_pred) < 5:
        return DriftResult("prediction", "ok", 1.0, "insufficient rows")
    ks = ks_2samp(ref_pred, cur_pred)
    if ks.pvalue < t["ks_pvalue_critical"]:
        sev = "critical"
    elif ks.pvalue < t["ks_pvalue_warning"]:
        sev = "warning"
    else:
        sev = "ok"
    return DriftResult("prediction", sev, float(ks.pvalue), f"ks={ks.statistic:.3f}")


def concept_drift(ref_resid: np.ndarray, cur_resid: np.ndarray) -> DriftResult:
    t = config.drift()["concept"]
    if len(ref_resid) < 5 or len(cur_resid) < 5:
        return DriftResult("concept", "ok", 0.0, "insufficient rows")
    ref_rmse = float(np.sqrt(np.mean(ref_resid ** 2)))
    cur_rmse = float(np.sqrt(np.mean(cur_resid ** 2)))
    if ref_rmse == 0:
        return DriftResult("concept", "ok", 0.0, "")
    delta_pct = (cur_rmse - ref_rmse) / ref_rmse * 100
    return DriftResult(
        "concept",
        _severity(delta_pct, t["rmse_delta_warning_pct"], t["rmse_delta_critical_pct"]),
        float(delta_pct),
        f"ref_rmse={ref_rmse:.2f}, cur_rmse={cur_rmse:.2f}",
    )


def quality_drift(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> DriftResult:
    t = config.drift()["quality"]
    worst = 0.0
    worst_col = ""
    for c in columns:
        if c not in reference.columns or c not in current.columns:
            continue
        a = reference[c].isna().mean()
        b = current[c].isna().mean()
        delta = abs(a - b)
        if delta > worst:
            worst = delta
            worst_col = c
    return DriftResult("quality", _severity(worst, t["null_delta_warning"], t["null_delta_critical"]),
                       worst, f"worst={worst_col}")


def combined(results: list[DriftResult]) -> DriftResult:
    order = {"ok": 0, "warning": 1, "critical": 2}
    worst = max(results, key=lambda r: order[r.severity])
    return DriftResult("overall", worst.severity, worst.metric, f"triggered_by={worst.signal}")