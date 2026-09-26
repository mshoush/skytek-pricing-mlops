"""Tuning page — interactive visualisations of the Optuna studies.

Three views:
    1. Leaderboard bar chart   — every study, sorted by MAE, colored by family
    2. Heatmap                 — population × channel grid, one subplot per family
    3. Hyperparameter explorer — scatter of hyperparameter vs MAE (CatBoost only)

Plus a small checkpoint summary (reads data/processed/v2/tuned_params.json).
"""
from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st
from lib import DATA_ROOT, api_get

CHANNELS = ("B2B", "B2C", "Combined")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def _flatten(rows: list[dict]) -> pd.DataFrame:
    flat = []
    for r in rows:
        entry = {
            "study":      r["run_name"],
            "population": r.get("population", "?"),
            "channel":    r.get("channel", "?"),
            "family":     r.get("family", "?"),
            "mae":        r.get("best_value"),
        }
        for k, v in (r.get("best_params") or {}).items():
            entry[k] = round(v, 6) if isinstance(v, float) else v
        flat.append(entry)
    df = pd.DataFrame(flat)
    df = df.dropna(subset=["mae"]).sort_values("mae").reset_index(drop=True)
    return df


def _load() -> tuple[pd.DataFrame | None, str | None]:
    lb = api_get("/tuning-leaderboard")
    if not lb or lb.get("status") != "ok":
        return None, (lb or {}).get("status", "no response")
    rows = lb.get("rows") or []
    if not rows:
        return None, "empty"
    return _flatten(rows), None


def _checkpoint_summary() -> dict | None:
    """Read the checkpoint file for the progress cards."""
    s = api_get("/tuning-status")
    if s and s.get("status") == "ready":
        return s
    fp = DATA_ROOT / "processed" / "v2" / "tuned_params.json"
    if not fp.exists():
        return None
    try:
        state = json.loads(fp.read_text())
    except Exception:
        return None
    return {
        "combos":    len(state),
        "ridges":    sum(1 for v in state.values() if v.get("ridge")),
        "catboosts": sum(1 for v in state.values() if v.get("catboost")),
    }


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------
def _render_summary(df: pd.DataFrame) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Studies",   len(df))
    c2.metric("Best MAE",  f"€{df['mae'].min():.2f}")
    c3.metric("Median MAE",f"€{df['mae'].median():.2f}")
    c4.metric("Worst MAE", f"€{df['mae'].max():.2f}")


def _render_bar(df: pd.DataFrame, family_filter: list[str]) -> None:
    sub = df[df["family"].isin(family_filter)].copy()
    if sub.empty:
        st.info("No studies match the current filter.")
        return

    # build a readable label
    sub["label"] = (
        sub["population"] + " / " + sub["channel"]
        + "  ·  " + sub["family"]
    )

    # params as a hover string
    param_cols = [c for c in sub.columns
                  if c not in ("study", "population", "channel",
                               "family", "mae", "label")]
    def _fmt_row(r):
        bits = [f"{c}={r[c]}" for c in param_cols if pd.notna(r.get(c))]
        return "<br>".join(bits) or "—"
    sub["params_str"] = sub.apply(_fmt_row, axis=1)

    sub = sub.sort_values("mae")
    fig = px.bar(
        sub, x="mae", y="label", orientation="h",
        color="family",
        hover_data={"mae": ":.2f", "params_str": True,
                    "population": True, "channel": True, "study": True},
        labels={"mae": "MAE (EUR)", "label": "", "family": "family"},
        title="Every study, sorted by best MAE (lower is better)",
    )
    fig.update_traces(
        customdata=sub[["params_str", "study"]].values,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "MAE: €%{x:.2f}<br>"
            "Params: %{customdata[0]}<br>"
            "Run: %{customdata[1]}<extra></extra>"
        ),
    )
    fig.update_layout(
        height=max(320, 24 * len(sub)),
        margin={"l": 200, "r": 40, "t": 60, "b": 40},
        showlegend=True,
        yaxis={"autorange": "reversed"},
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_heatmap(df: pd.DataFrame) -> None:
    families = sorted(df["family"].unique())
    if not families:
        return

    tabs = st.tabs([f"MAE · {f}" for f in families])
    for fam, tab in zip(families, tabs, strict=False):
        with tab:
            sub = df[df["family"] == fam].copy()
            if sub.empty:
                st.info(f"No {fam} studies.")
                continue

            pivot = sub.pivot_table(
                index="population", columns="channel",
                values="mae", aggfunc="min",
            )
            # stable ordering
            pops = [p for p in ["Gen8", "Gen10", "Gen11", "Gen11_B", "AllGen"]
                    if p in pivot.index] + [p for p in pivot.index
                                            if p not in ("Gen8", "Gen10",
                                                         "Gen11", "Gen11_B",
                                                         "AllGen")]
            cols = [c for c in CHANNELS if c in pivot.columns] + \
                   [c for c in pivot.columns if c not in CHANNELS]
            pivot = pivot.reindex(index=pops, columns=cols)

            fig = px.imshow(
                pivot, text_auto=".1f", aspect="auto",
                color_continuous_scale="RdYlGn_r",
                labels={"color": "MAE (EUR)"},
                title=f"{fam} — best MAE per (population, channel)",
            )
            fig.update_layout(
                height=60 + 60 * len(pops),
                margin={"l": 100, "r": 40, "t": 60, "b": 60},
            )
            st.plotly_chart(fig, use_container_width=True)

            # best-cell annotation
            best_cell = pivot.stack().idxmin()
            best_val = float(pivot.stack().min())
            st.caption(
                f"Best cell: **{best_cell[0]} × {best_cell[1]}** "
                f"@ €{best_val:.2f}"
            )


def _render_hyperparameter_scatter(df: pd.DataFrame) -> None:
    cb = df[df["family"].str.contains("catboost", case=False, na=False)].copy()
    if cb.empty:
        st.info("No CatBoost studies to explore.")
        return

    param_cols = [c for c in cb.columns
                  if c not in ("study", "population", "channel",
                               "family", "mae")]
    if not param_cols:
        st.info("No hyperparameters recorded for CatBoost studies.")
        return

    col_x, col_c = st.columns([3, 1])
    x_param = col_x.selectbox("Hyperparameter", param_cols, key="tune_x")
    color_by = col_c.selectbox(
        "Color by", ["population", "channel", "family"],
        key="tune_color",
    )

    fig = px.scatter(
        cb, x=x_param, y="mae", color=color_by,
        hover_data={"study": True, "mae": ":.2f",
                    **{p: True for p in param_cols if p != x_param}},
        labels={"mae": "MAE (EUR)", x_param: x_param},
        title=f"MAE vs {x_param} (CatBoost studies)",
    )
    fig.update_traces(marker={"size": 12, "line": {"width": 1, "color": "white"}})
    fig.update_layout(height=420,
                      margin={"l": 60, "r": 40, "t": 60, "b": 60})
    st.plotly_chart(fig, use_container_width=True)

    # winner
    winner = cb.sort_values("mae").iloc[0]
    with st.expander("Winning CatBoost configuration", expanded=False):
        st.json({
            "study":      winner["study"],
            "population": winner["population"],
            "channel":    winner["channel"],
            "mae":        round(float(winner["mae"]), 2),
            "params":     {p: float(winner[p]) if isinstance(winner[p], int | float) else winner[p]
                           for p in param_cols},
        })


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------
def render() -> None:
    st.header("Tuning")
    st.caption(
        "Interactive view of the Optuna studies driving the training pipeline. "
        "Hyperparameters are chosen per (population, channel) and consumed by "
        "the `rolling_ridge`, `rolling_catboost_tuned`, and "
        "`rolling_catboost_mono` families."
    )

    # progress cards
    cp = _checkpoint_summary()
    if cp:
        c1, c2, c3 = st.columns(3)
        c1.metric("Combinations tuned", cp.get("combos", 0))
        c2.metric("Ridge studies",      cp.get("ridges", 0))
        c3.metric("CatBoost studies",   cp.get("catboosts", 0))
        st.divider()

    # leaderboard data
    df, err = _load()
    if df is None:
        st.info(
            f"Leaderboard unavailable (`{err}`). "
            "The MLflow tracking server must be reachable from the API "
            "container and the `skytek_pricing_tuning` experiment must have "
            "completed studies."
        )
        return

    _render_summary(df)
    st.divider()

    # filter
    c1, c2 = st.columns(2)
    fams = sorted(df["family"].unique())
    sel_fams = c1.multiselect("Family", fams, default=fams)
    pops = sorted(df["population"].unique())
    sel_pops = c2.multiselect("Population", pops, default=pops)
    df = df[df["population"].isin(sel_pops)]

    st.subheader("Leaderboard")
    _render_bar(df, sel_fams)

    st.subheader("Population × channel grid")
    _render_heatmap(df[df["family"].isin(sel_fams)])

    st.subheader("Hyperparameter explorer")
    _render_hyperparameter_scatter(df[df["family"].isin(sel_fams)])

    with st.expander("Raw data", expanded=False):
        st.dataframe(df, use_container_width=True, hide_index=True)
