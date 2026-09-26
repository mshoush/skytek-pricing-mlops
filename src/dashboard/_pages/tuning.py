"""Tuning page — Optuna results from the checkpoint and from MLflow.

Two sections:
    1. Progress checkpoint — reads data/processed/v2/tuned_params.json
       via the API's /tuning-status endpoint.
    2. Leaderboard — queries the MLflow tuning experiment via the API's
       /tuning-leaderboard endpoint and shows a sorted table of studies.
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st
from lib import DATA_ROOT, api_get


# ---------------------------------------------------------------------------
# Section 1 — checkpoint progress
# ---------------------------------------------------------------------------
def _render_checkpoint_section() -> dict | None:
    st.subheader("Checkpoint progress")
    st.caption(
        "The `tuning` Airflow DAG writes `data/processed/v2/tuned_params.json` "
        "as each study completes. `pipelines/train_v2` consumes this file "
        "when fitting the `rolling_ridge` and `rolling_catboost_tuned` "
        "families."
    )

    status = api_get("/tuning-status")
    if not status or status.get("status") == "not_run":
        # fall back to local file read
        fp = DATA_ROOT / "processed" / "v2" / "tuned_params.json"
        if fp.exists():
            state = json.loads(fp.read_text())
            status = {
                "status": "ready",
                "combos": len(state),
                "ridges": sum(1 for v in state.values() if v.get("ridge")),
                "catboosts": sum(1 for v in state.values() if v.get("catboost")),
                "paths": list(state.keys()),
            }
        else:
            st.info(
                "No tuning results yet. Run `make tune` or wait for the "
                "weekly `tuning` Airflow DAG to fire."
            )
            return None

    c1, c2, c3 = st.columns(3)
    c1.metric("Combinations tuned", status["combos"])
    c2.metric("Ridge studies",      status["ridges"])
    c3.metric("CatBoost studies",   status["catboosts"])

    return status


# ---------------------------------------------------------------------------
# Section 2 — MLflow leaderboard
# ---------------------------------------------------------------------------
def _flatten_leaderboard(rows: list[dict]) -> pd.DataFrame:
    """Turn the leaderboard rows into a flat table for display."""
    flat = []
    for r in rows:
        entry = {
            "study":      r["run_name"],
            "population": r["population"],
            "family":     r["family"],
            "best_value": r["best_value"],
        }
        for k, v in (r.get("best_params") or {}).items():
            if isinstance(v, float):
                entry[k] = round(v, 6)
            else:
                entry[k] = v
        flat.append(entry)
    df = pd.DataFrame(flat)
    return df


def _render_leaderboard_section() -> None:
    st.subheader("MLflow leaderboard")
    st.caption(
        "Every Optuna study logs to MLflow as a parent run with 20 nested "
        "trial runs. This table pulls the winning params and best MAE for "
        "each study. Full trial histories: "
        "[http://localhost:5000](http://localhost:5000) → experiment "
        "`skytek_pricing_tuning`."
    )

    lb = api_get("/tuning-leaderboard")
    if not lb or lb.get("status") != "ok":
        st.info(
            f"Leaderboard unavailable (`{lb.get('status', 'no response') if lb else 'no response'}`). "
            "The MLflow tracking server may not be reachable from the API "
            "container."
        )
        return

    rows = lb.get("rows") or []
    if not rows:
        st.info(
            "No tuning studies logged yet. The experiment "
            "`skytek_pricing_tuning` will populate as soon as the tuning "
            "DAG starts producing studies."
        )
        return

    df = _flatten_leaderboard(rows)

    # filters
    c1, c2 = st.columns(2)
    pop_options = sorted(df["population"].dropna().unique())
    fam_options = sorted(df["family"].dropna().unique())
    pops = c1.multiselect("Population", pop_options, default=pop_options)
    fams = c2.multiselect("Family",     fam_options, default=fam_options)

    view = df[df["population"].isin(pops) & df["family"].isin(fams)]

    st.dataframe(
        view.style.format({"best_value": "{:.2f}"}, na_rep="—"),
        use_container_width=True,
        hide_index=True,
    )

    # quick stats
    st.caption(
        f"{len(view)} studies shown · "
        f"best MAE: €{view['best_value'].min():.2f} · "
        f"worst MAE: €{view['best_value'].max():.2f}"
    )

    with st.expander("Raw JSON"):
        st.json(rows)


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------
def render() -> None:
    st.header("Tuning")
    st.caption(
        "Optuna + Hyperband hyperparameter search for each "
        "(population, channel, family) over the rolling backtest. Results "
        "feed the training pipeline's `rolling_ridge`, "
        "`rolling_catboost_tuned`, and `rolling_catboost_mono` families."
    )

    _render_checkpoint_section()
    st.divider()
    _render_leaderboard_section()

    st.divider()
    st.caption(
        "The `tuning` Airflow DAG runs weekly (Sunday 03:00 UTC). "
        "Set `TUNING_HOST_DISPATCH=true` in the airflow service env to "
        "have the DAG orchestrate a host-side `make tune` instead of "
        "running the sweep on the airflow container's CPU."
    )
