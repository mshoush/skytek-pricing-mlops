"""Slide Deck — the six-step data science lifecycle, mapped to Skytek.

Three views:
    1. Overview       — the loop diagram (six steps, hero title)
    2. Step-by-step   — one step at a time, with details and Skytek mapping
    3. Implementation — a table mapping each step to files, DAGs, artifacts
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Step content
# ---------------------------------------------------------------------------
STEPS = [
    {
        "n":     1,
        "name":  "Business understanding",
        "prompt": "What are we trying to solve?",
        "skytek": (
            "Predict a fair market price for every used aircraft part Skytek "
            "sells, with a **confidence interval** that supports an automatic "
            "quote or flags it for human review. Secondary goal: evaluate bulk "
            "offers like Neptune's €370k bid without relying on gut feel."
        ),
        "deliverable": "A pricing policy + offer-acceptance rule, agreed with the business.",
        "files": [
            "configs/pipeline.yaml (review threshold)",
            "configs/offers/neptune_2026_10.yaml",
            "src/offer/recommender.py",
        ],
        "questions": [
            "What price should each segment clear at?",
            "When should we accept a bulk offer below the model's point estimate?",
            "How much uncertainty is acceptable before auto-quoting?",
        ],
    },
    {
        "n":     2,
        "name":  "Data understanding",
        "prompt": "What data do we have/need?",
        "skytek": (
            "3,800 historical transactions across Gen 8 / 10 / 11, three grades, "
            "three storage tiers, and B2B / B2C channels. Each row carries "
            "`sale_date`, `release_date`, `grade`, `storage_gb`, `customer_type`, "
            "`total_price`. **No missing values, no label leakage** — the "
            "feature-engineering pipeline enforces this with leakage-safe "
            "rolling aggregates."
        ),
        "deliverable": "A dataset with per-generation coverage known and documented.",
        "files": [
            "data/raw/dataset2026.parquet",
            "data/interim/listings.parquet",
            "data/processed/features.parquet",
            "src/features/build.py",
        ],
        "questions": [
            "How many months of history does Gen 11 have vs Gen 8?",
            "Are any price distributions fat-tailed (justifying log transform)?",
            "Do channels price differently for the same device?",
        ],
    },
    {
        "n":     3,
        "name":  "Features Engineering",
        "prompt": "What features are needed?",
        "skytek": (
            "Two categories: **static descriptors** (age at sale, months on "
            "market, calendar features) and **segment-level dynamics** "
            "(rolling 30-day price and volume, 3-month median, 6-month log-price "
            "slope). Every rolling feature is computed with a `shift(1)` inside "
            "the segment group, so a row never sees its own target."
        ),
        "deliverable": "16 engineered features, leakage-safe, deterministic.",
        "files": [
            "src/features/build.py",
            "configs/schema.yaml",
        ],
        "questions": [
            "Which features carry signal, and which are just noise?",
            "Does the age → price relationship stay monotone on every segment?",
            "How wide is the correlation matrix — is multicollinearity an issue?",
        ],
    },
    {
        "n":     4,
        "name":  "Model design & selection",
        "prompt": "Which model fits, and how do we train and evaluate it?",
        "skytek": (
            "Not one model — a **routing-table ensemble**. For each "
            "(population × channel) segment we fit up to six families "
            "(rule-based baselines, ridge, three CatBoost variants), evaluate "
            "each on a rolling backtest, and pick the winner per cell. "
            "Conformal intervals on every prediction. Optuna tunes the CatBoost "
            "hyperparameters per segment."
        ),
        "deliverable": "90 trained model bundles + a 54-row routing table.",
        "files": [
            "src/models/families.py",
            "src/models/backtest.py",
            "src/models/tuning.py",
            "pipelines/train_v2.py",
            "configs/routing.yaml",
        ],
        "questions": [
            "Does the tuned CatBoost beat the untuned one?",
            "Does the monotone-age constraint pay for itself?",
            "Which segments does AllGen win vs the specific population?",
        ],
    },
    {
        "n":     5,
        "name":  "Serving & deployment",
        "prompt": "How do we deliver a reliable, scalable, and maintainable system?",
        "skytek": (
            "FastAPI exposes `/predict`, `/predict/batch`, `/model-info`, "
            "`/health`. Streamlit provides the operator dashboard. Airflow "
            "orchestrates the daily / weekly / 6-hourly DAGs. The whole thing "
            "runs as an 8-service Docker Compose stack, deployable in one "
            "`make up`."
        ),
        "deliverable": "A running stack with 7 UIs and a versioned API.",
        "files": [
            "src/api/main.py",
            "src/api/service.py",
            "src/api/predictor.py",
            "docker-compose.yml",
            "Makefile",
        ],
        "questions": [
            "What's the latency of one prediction?",
            "How quickly can we ship a model update?",
            "Can a non-engineer navigate the stack?",
        ],
    },
    {
        "n":     6,
        "name":  "Continuous Monitoring",
        "prompt": "How do we detect issues and know when to update it?",
        "skytek": (
            "Four drift detectors — data PSI, prediction KS, concept RMSE ratio, "
            "quality novelty — combined into one severity score. Every 6 hours "
            "the `inference_monitoring` DAG runs them, pushes metrics to "
            "Pushgateway, and if severity is `critical`, triggers the training "
            "DAG automatically. Prometheus + Grafana surface the signals."
        ),
        "deliverable": "A closed-loop retraining pipeline with no human in the loop.",
        "files": [
            "src/monitoring/drift.py",
            "dags/inference_monitoring_dag.py",
            "infrastructure/docker/prometheus/alert_rules.yml",
        ],
        "questions": [
            "How often does drift actually trigger retraining?",
            "Is a critical drift score actionable or just noise?",
            "What happened to the model version the last time it fired?",
        ],
    },
]


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------
def _hero() -> None:
    st.markdown(
        """
        <div style="text-align:center;padding:2rem 0 1rem 0;">
          <h1 style="font-size:3rem;color:#5a2d82;margin-bottom:0.5rem;">
            Six Steps. Stronger Business.
          </h1>
          <p style="font-size:1.2rem;color:#666;max-width:680px;margin:0 auto;">
            A practical framework to design, build, and deliver data science
            systems that create real impact.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _loop_diagram() -> None:
    """Render the six-step loop as a Plotly figure."""
    import numpy as np

    # positions on a circle (starting at top, going clockwise)
    n = len(STEPS)
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n + 1)[:n]
    radius = 1.0
    xs = radius * np.cos(angles)
    ys = radius * np.sin(angles)

    fig = go.Figure()

    # center circle
    fig.add_shape(
        type="circle", x0=-0.28, y0=-0.28, x1=0.28, y1=0.28,
        fillcolor="#5a2d82", line={"color": "#5a2d82", "width": 0},
    )
    fig.add_annotation(
        x=0, y=0.03, text="<b>Data Science</b><br>Lifecycle",
        showarrow=False, font={"color": "white", "size": 14},
    )

    # step nodes
    for i, s in enumerate(STEPS):
        fig.add_shape(
            type="circle",
            x0=xs[i] - 0.20, y0=ys[i] - 0.20,
            x1=xs[i] + 0.20, y1=ys[i] + 0.20,
            fillcolor="white", line={"color": "#5a2d82", "width": 2},
        )
        fig.add_annotation(
            x=xs[i], y=ys[i] + 0.04,
            text=f"<b>{s['n']}</b>",
            showarrow=False, font={"color": "#5a2d82", "size": 16},
        )
        fig.add_annotation(
            x=xs[i], y=ys[i] - 0.08,
            text=s["name"].replace(" & ", "<br>&amp; "),
            showarrow=False, font={"color": "#5a2d82", "size": 9},
        )

    # arc arrows between consecutive steps
    for i in range(n):
        x0, y0 = xs[i], ys[i]
        x1, y1 = xs[(i + 1) % n], ys[(i + 1) % n]
        fig.add_annotation(
            x=x1 + (x0 - x1) * 0.35,
            y=y1 + (y0 - y1) * 0.35,
            ax=x0 + (x1 - x0) * 0.35,
            ay=y0 + (y1 - y0) * 0.35,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=2, arrowsize=1.2,
            arrowwidth=1.5, arrowcolor="#5a2d82",
            text="",
        )

    fig.update_layout(
        xaxis={"visible": False, "range": [-1.6, 1.6]},
        yaxis={"visible": False, "range": [-1.6, 1.6], "scaleanchor": "x"},
        height=620,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        plot_bgcolor="white",
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------
def _view_overview() -> None:
    _hero()
    _loop_diagram()
    st.caption(
        "The loop is closed: monitoring detects drift → triggers retraining → "
        "the new model is promoted → serving picks it up → monitoring starts "
        "again on fresher data."
    )


def _step_card(s: dict, expanded: bool = True) -> None:
    with st.expander(
        f"**{s['n']}. {s['name']}** — *{s['prompt']}*",
        expanded=expanded,
    ):
        st.markdown(s["skytek"])
        st.markdown(f"**Deliverable:** {s['deliverable']}")

        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown("**Key questions**")
            for q in s["questions"]:
                st.markdown(f"- {q}")
        with c2:
            st.markdown("**Where it lives in the repo**")
            for f in s["files"]:
                st.code(f, language=None)


def _view_step_by_step() -> None:
    st.markdown(
        '<h2 style="color:#5a2d82;">The six steps, one at a time</h2>',
        unsafe_allow_html=True,
    )

    step_idx = st.radio(
        "Step",
        options=list(range(len(STEPS))),
        format_func=lambda i: f"{STEPS[i]['n']}. {STEPS[i]['name']}",
        horizontal=True,
        label_visibility="collapsed",
    )
    _step_card(STEPS[step_idx], expanded=True)

    st.divider()
    st.caption("All six steps, collapsed for reference:")
    for i, s in enumerate(STEPS):
        if i != step_idx:
            _step_card(s, expanded=False)


def _view_implementation() -> None:
    st.markdown(
        '<h2 style="color:#5a2d82;">Where each step lives in the codebase</h2>',
        unsafe_allow_html=True,
    )

    rows = []
    for s in STEPS:
        rows.append({
            "Step":        f"{s['n']}. {s['name']}",
            "Question":    s["prompt"],
            "Deliverable": s["deliverable"],
            "Files":       ", ".join(s["files"][:2]) + (
                " …" if len(s["files"]) > 2 else ""
            ),
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.divider()

    st.markdown("**DAG map** — how the six steps map to Airflow")
    dag_map = pd.DataFrame([
        {"DAG": "ingestion",            "Steps covered": "2, 3",     "Schedule": "daily 06:00"},
        {"DAG": "tuning",               "Steps covered": "4",        "Schedule": "weekly Sun 03:00"},
        {"DAG": "training",             "Steps covered": "4, 5",     "Schedule": "weekly Mon 04:00 + on-drift"},
        {"DAG": "inference_monitoring", "Steps covered": "6",        "Schedule": "every 6h"},
    ])
    st.dataframe(dag_map, use_container_width=True, hide_index=True)

    st.markdown(
        "**The loop is closed.** Step 6 (monitoring) triggers step 4 (training) "
        "via a `TriggerDagRunOperator` when drift severity is `critical`. No "
        "human intervention between detection and a new model in production."
    )


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------
def render() -> None:
    st.markdown(
        '<h1 style="color:#5a2d82;margin-bottom:0;">Slide Deck</h1>',
        unsafe_allow_html=True,
    )
    st.caption(
        "The six-step data science lifecycle, applied to Skytek Pricing. "
        "Screenshots of this page drop into the write-up as slides."
    )

    tabs = st.tabs(["Overview", "Step by step", "Implementation map"])
    with tabs[0]:
        _view_overview()
    with tabs[1]:
        _view_step_by_step()
    with tabs[2]:
        _view_implementation()
