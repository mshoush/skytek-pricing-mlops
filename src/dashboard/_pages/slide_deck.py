"""Slide Deck — the six-step data science lifecycle, walked through live data.

Rebuilt so that each step is backed by an actual figure pulled from the
current run's artifacts — not prose. Reviewers can click into any step and
see the numbers the pipeline produced.

Three top-level tabs:
    1. Overview      — hero stats + interactive loop + step picker
    2. Walkthrough   — one step per sub-tab, each with 1–2 live figures
    3. Implementation — artifact inventory + DAG map
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from lib import DATA_ROOT, MODELS_ROOT, REPORTS_ROOT, load_dataframe
from plotly.subplots import make_subplots

TARGET_GENERATIONS = [8, 10, 11]
PALETTE = {
    "purple": "#5a2d82",
    "blue":   "#1f3a6e",
    "light":  "#9ec9e2",
    "mid":    "#5a7bc4",
    "accent": "#f0ad4e",
    "danger": "#c0392b",
    "ok":     "#2e7d32",
}


# =============================================================================
# Data loaders — read once, cache
# =============================================================================
@st.cache_data(ttl=60, show_spinner=False)
def _load_features() -> pd.DataFrame | None:
    p = DATA_ROOT / "processed" / "features.parquet"
    if not p.exists():
        return None
    df = load_dataframe(str(p))
    if df is None or df.empty:
        return None
    # normalise for charts
    if "grade" not in df.columns and "appearance" in df.columns:
        df["grade"] = df["appearance"]
    if "sale_date" in df.columns:
        df["sale_date"] = pd.to_datetime(df["sale_date"])
    if "generation" in df.columns:
        df["generation"] = pd.to_numeric(df["generation"], errors="coerce")
    return df


@st.cache_data(ttl=60, show_spinner=False)
def _load_routing() -> dict:
    for p in (MODELS_ROOT / "routing_table.json",
              DATA_ROOT / "routing_table.json"):
        if p.exists():
            try:
                return json.loads(Path(p).read_text())
            except Exception:
                pass
    return {}


@st.cache_data(ttl=60, show_spinner=False)
def _load_conformal() -> dict:
    for p in (MODELS_ROOT / "conformal_q.json",
              DATA_ROOT / "conformal_q.json"):
        if p.exists():
            try:
                return json.loads(Path(p).read_text())
            except Exception:
                pass
    return {}


@st.cache_data(ttl=60, show_spinner=False)
def _load_evidence() -> pd.DataFrame | None:
    """Backtest evidence — the model x population roll-up."""
    for p in (DATA_ROOT / "processed" / "v2" / "backtest_evidence_by_model.csv",
              REPORTS_ROOT / "v2" / "backtest_evidence_by_model.csv"):
        if p.exists():
            try:
                return pd.read_csv(p)
            except Exception:
                pass
    return None


@st.cache_data(ttl=60, show_spinner=False)
def _load_promotion_state() -> dict:
    for p in (MODELS_ROOT / "promotion_state.json",
              DATA_ROOT / "promotion_state.json"):
        if p.exists():
            try:
                return json.loads(Path(p).read_text())
            except Exception:
                pass
    return {}


# =============================================================================
# Step definitions
# =============================================================================
STEPS = [
    {
        "n": 1,
        "key": "business",
        "name": "Business understanding",
        "prompt": "What are we trying to solve?",
        "summary": (
            "Predict a fair market price for every used aircraft part Skytek "
            "sells, with a **confidence interval** that supports an automatic "
            "quote or flags it for human review. Secondary goal: evaluate bulk "
            "offers like Neptune's €370k bid without relying on gut feel."
        ),
        "deliverable": "A pricing policy + offer-acceptance rule, agreed with the business.",
        "files": [
            "configs/pipeline.yaml",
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
        "n": 2,
        "key": "data",
        "name": "Data understanding",
        "prompt": "What data do we have, and what is its shape?",
        "summary": (
            "627k historical transactions across Gen 8 / 10 / 11, three "
            "grades, five storage tiers, and B2B / B2C channels. Each row "
            "carries `sale_date`, `release_date`, `grade`, `storage_gb`, "
            "`customer_type`, `total_price`. **No label leakage** — every "
            "rolling feature is computed with a horizon shift inside the "
            "segment group."
        ),
        "deliverable": "A dataset with per-generation coverage known and documented.",
        "files": [
            "data/raw/dataset2026.parquet",
            "data/processed/features.parquet",
            "src/features/build.py",
        ],
        "questions": [
            "How many months of history does Gen 11 have vs Gen 8?",
            "Is price fat-tailed (justifying log1p transform)?",
            "Do B2B and B2C channels price the same device differently?",
        ],
    },
    {
        "n": 3,
        "key": "features",
        "name": "Feature engineering",
        "prompt": "What features are needed, and are they leak-free?",
        "summary": (
            "**19 features** from a single source of truth (`src/features/spec.py`): "
            "5 static (age, launch price, grade ordinal, storage, calendar "
            "index) + 9 categorical (generation, channel, five interactions, "
            "country, colour) + 5 segment dynamics (rolling medians, momentum, "
            "slope). Every rolling feature is built with a `shift(horizon)` "
            "inside the segment group — a row never sees its own target."
        ),
        "deliverable": "19 engineered features, leakage-safe, deterministic.",
        "files": [
            "src/features/spec.py",
            "src/features/build.py",
            "src/features/segment_dynamics.py",
        ],
        "questions": [
            "Which features carry signal, and which are just noise?",
            "Is the age→price relationship monotone on every segment?",
            "Does the categorical interaction set earn its keep?",
        ],
    },
    {
        "n": 4,
        "key": "models",
        "name": "Model design & selection",
        "prompt": "Which model fits, and how do we evaluate it?",
        "summary": (
            "Not one model — a **routing-table ensemble**. For each "
            "(population × channel) segment we fit up to six families "
            "(two rule-based baselines, ridge, three CatBoost variants), "
            "evaluate each on a 2-month-ahead rolling backtest, and route "
            "each forecast cell to whichever family won its own held-out MAE "
            "with a 5% simplicity tolerance. Conformal intervals are "
            "calibrated per cell. Optuna tunes CatBoost per population."
        ),
        "deliverable": "Per-segment model bundles + a routing table + conformal intervals.",
        "files": [
            "src/models/families.py",
            "src/models/backtest.py",
            "src/models/tuning.py",
            "pipelines/train_v2.py",
        ],
        "questions": [
            "Does the tuned CatBoost beat the untuned one?",
            "Does the monotone-age constraint pay for itself?",
            "Which cells route to a specific population vs the pooled AllGen?",
        ],
    },
    {
        "n": 5,
        "key": "serving",
        "name": "Serving & deployment",
        "prompt": "How do we deliver a reliable, scalable system?",
        "summary": (
            "FastAPI exposes nine endpoints — `/predict`, `/predict/batch`, "
            "`/forecast` (Task 1), `/offer` (Task 2), `/model-info`, "
            "`/health`, `/metrics`, `/tuning-status`, `/tuning-leaderboard`. "
            "Streamlit provides ten operator pages. Airflow orchestrates the "
            "four DAGs. The whole thing runs as an 8-service Docker Compose "
            "stack — one `make up`."
        ),
        "deliverable": "A running stack with 7 UIs and a versioned API.",
        "files": [
            "src/api/main.py",
            "src/api/service.py",
            "src/forecast/",
            "docker-compose.yml",
        ],
        "questions": [
            "What's the latency of one prediction?",
            "How quickly can we ship a model update?",
            "Can a non-engineer navigate the stack?",
        ],
    },
    {
        "n": 6,
        "key": "monitoring",
        "name": "Continuous monitoring",
        "prompt": "How do we detect issues and know when to update?",
        "summary": (
            "Four drift detectors — data PSI, prediction KS, concept RMSE "
            "ratio, quality novelty — combined into one severity score. "
            "Every 6 hours the `inference_monitoring` DAG runs them, pushes "
            "metrics to Pushgateway, and if severity is `critical`, triggers "
            "the training DAG automatically. Prometheus + Grafana surface "
            "the signals."
        ),
        "deliverable": "A closed-loop retraining pipeline with no human in the loop.",
        "files": [
            "src/monitoring/drift.py",
            "dags/inference_monitoring_dag.py",
            "infrastructure/docker/prometheus/alert_rules.yml",
        ],
        "questions": [
            "How often does drift actually trigger retraining?",
            "Is a critical drift score actionable or noise?",
            "What happened the last time it fired?",
        ],
    },
]


# =============================================================================
# Hero + loop diagram
# =============================================================================
def _hero_stats() -> None:
    """Live metrics pulled from artifacts — headline numbers for the deck."""
    df = _load_features()
    routing = _load_routing()
    conformal = _load_conformal()
    promo = _load_promotion_state()

    n_rows = len(df) if df is not None else 0
    n_cells = len(routing)
    n_q_hat = len(conformal)
    n_months = 0
    if df is not None and "sale_date" in df.columns:
        n_months = df["sale_date"].dt.to_period("M").nunique()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Transactions", f"{n_rows:,}" if n_rows else "—")
    c2.metric("Months of history", n_months or "—")
    c3.metric("Forecast cells routed", n_cells or "—")
    c4.metric("Conformal segments", n_q_hat or "—")
    version = promo.get("version", "—")
    mae = promo.get("mae")
    c5.metric(
        "Production version",
        f"v{version}" if version != "—" else "—",
        delta=(f"MAE €{mae:.2f}" if mae is not None else None),
    )


def _hero() -> None:
    st.markdown(
        """
        <div style="text-align:center;padding:1.5rem 0 0.5rem 0;">
          <h1 style="font-size:3.2rem;color:#5a2d82;margin-bottom:0.3rem;
                     font-weight:700;letter-spacing:-0.02em;">
            Six Steps. Stronger Business.
          </h1>
          <p style="font-size:1.15rem;color:#555;max-width:740px;
                    margin:0 auto 0.5rem auto;line-height:1.5;">
            A practical framework to design, build, and deliver data science
            systems that create real impact — walked through with the live
            Skytek pricing pipeline.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
def _loop_diagram(highlight: int | None = None) -> None:
    """Six-step loop — coloured phase cards, badges, hover tooltips."""
    import textwrap

    # ----- step colours grouped by lifecycle phase ---------------------
    # 1–2 define the problem (blues), 3 designs features (purple),
    # 4–5 build and ship (ambers), 6 closes the loop (green).
    PHASE_COLOR = {
        1: "#1e40af",  # deep blue
        2: "#2563eb",  # blue
        3: "#7c3aed",  # purple
        4: "#d97706",  # amber
        5: "#f59e0b",  # light amber
        6: "#059669",  # green
    }
    PHASE_NAME = {
        1: "Define",
        2: "Discover",
        3: "Design",
        4: "Build",
        5: "Ship",
        6: "Monitor",
    }
    ACCENT = PALETTE["accent"]  # for the highlighted step

    # Hexagon positions — clockwise from top
    positions = {
        1: (0.0,   2.30),
        2: (2.10,  1.15),
        3: (2.10, -1.15),
        4: (0.0,  -2.30),
        5: (-2.10, -1.15),
        6: (-2.10,  1.15),
    }
    CARD_W, CARD_H, CARD_R = 2.6, 1.05, 0.16
    HUB_R = 0.70

    def _rounded_rect_path(x, y, w, h, r):
        x0, y0 = x - w / 2, y - h / 2
        x1, y1 = x + w / 2, y + h / 2
        return (
            f"M {x0 + r},{y0} "
            f"L {x1 - r},{y0} Q {x1},{y0} {x1},{y0 + r} "
            f"L {x1},{y1 - r} Q {x1},{y1} {x1 - r},{y1} "
            f"L {x0 + r},{y1} Q {x0},{y1} {x0},{y1 - r} "
            f"L {x0},{y0 + r} Q {x0},{y0} {x0 + r},{y0} Z"
        )

    def _edge_point(cx, cy, w, h, ux, uy):
        ts = []
        if abs(ux) > 1e-9:
            ts.append((w / 2) / abs(ux))
        if abs(uy) > 1e-9:
            ts.append((h / 2) / abs(uy))
        if not ts:
            return cx, cy
        t = min(ts)
        return cx + ux * t, cy + uy * t

    fig = go.Figure()

    # Background panel with a subtle gradient feel
    fig.add_shape(
        type="rect", x0=-3.8, y0=-3.0, x1=3.8, y1=3.0,
        fillcolor="#fbfaff", line={"width": 0}, layer="below",
    )

    # Optional phase-legend box in the top-left
    fig.add_shape(
        type="rect", x0=-3.7, y0=2.55, x1=-1.7, y1=2.95,
        fillcolor="rgba(255,255,255,0.9)",
        line={"color": "#e5e5ee", "width": 1},
    )
    fig.add_annotation(
        x=-3.6, y=2.88, xanchor="left",
        text="<b>PHASES</b>",
        showarrow=False,
        font={"size": 9, "color": "#888"},
    )
    fig.add_annotation(
        x=-3.6, y=2.72, xanchor="left",
        text=(
            f"<span style='color:{PHASE_COLOR[1]}'>●</span> Define  "
            f"<span style='color:{PHASE_COLOR[3]}'>●</span> Design  "
            f"<span style='color:{PHASE_COLOR[4]}'>●</span> Build"
        ),
        showarrow=False, font={"size": 8.5, "color": "#555"},
    )

    # ----- arrows drawn first (behind cards) ---------------------------
    for a, b in [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1)]:
        xa, ya = positions[a]
        xb, yb = positions[b]
        dx, dy = xb - xa, yb - ya
        mag = (dx ** 2 + dy ** 2) ** 0.5
        ux, uy = dx / mag, dy / mag

        x_s, y_s = _edge_point(xa, ya, CARD_W, CARD_H, ux, uy)
        x_e, y_e = _edge_point(xb, yb, CARD_W, CARD_H, -ux, -uy)

        # Arrows emanate in the source step's colour, fade toward the target
        fig.add_annotation(
            x=x_e, y=y_e, ax=x_s, ay=y_s,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=2, arrowsize=1.3,
            arrowwidth=2, arrowcolor="#c4b5fd",
            text="",
        )

    # ----- central hub -------------------------------------------------
    fig.add_shape(
        type="circle",
        x0=-HUB_R, y0=-HUB_R, x1=HUB_R, y1=HUB_R,
        fillcolor=PALETTE["purple"], line={"width": 0},
    )
    # Inner ring for a bit of depth
    fig.add_shape(
        type="circle",
        x0=-HUB_R + 0.08, y0=-HUB_R + 0.08,
        x1=HUB_R - 0.08, y1=HUB_R - 0.08,
        fillcolor="rgba(255,255,255,0.10)", line={"width": 0},
    )
    fig.add_annotation(
        x=0, y=0.24,
        text="<b>THE LOOP</b>",
        showarrow=False,
        font={"color": "rgba(255,255,255,0.65)",
              "size": 9, "family": "Inter, sans-serif"},
    )
    fig.add_annotation(
        x=0, y=-0.05,
        text="<b>Data<br>Science</b>",
        showarrow=False,
        font={"color": "white", "size": 15},
    )
    fig.add_annotation(
        x=0, y=-0.32,
        text="Lifecycle",
        showarrow=False,
        font={"color": "rgba(255,255,255,0.75)",
              "size": 10, "style": "italic"},
    )

    # ----- step cards --------------------------------------------------
    for s in STEPS:
        n = s["n"]
        x, y = positions[n]
        is_hl = (highlight == n)
        colour = PHASE_COLOR[n]

        # Card fill: tinted when highlighted, white otherwise
        card_fill = "#fff7e6" if is_hl else "white"
        card_stroke = ACCENT if is_hl else "#d4c5e6"
        stroke_width = 2.5 if is_hl else 1.2

        # Drop shadow (drawn slightly offset behind the card)
        fig.add_shape(
            type="path",
            path=_rounded_rect_path(x + 0.04, y - 0.04,
                                    CARD_W, CARD_H, CARD_R),
            fillcolor="rgba(90,45,130,0.06)",
            line={"width": 0},
        )

        # Card body
        fig.add_shape(
            type="path",
            path=_rounded_rect_path(x, y, CARD_W, CARD_H, CARD_R),
            fillcolor=card_fill,
            line={"color": card_stroke, "width": stroke_width},
        )

        # Left phase strip
        fig.add_shape(
            type="rect",
            x0=x - CARD_W / 2 + 0.02,
            y0=y - CARD_H / 2 + 0.08,
            x1=x - CARD_W / 2 + 0.10,
            y1=y + CARD_H / 2 - 0.08,
            fillcolor=colour,
            line={"width": 0},
        )

        # Phase label (uppercase, small, faint) — top-left of card
        fig.add_annotation(
            x=x - CARD_W / 2 + 0.22, y=y + 0.32,
            text=f"<b>{PHASE_NAME[n].upper()}</b>",
            showarrow=False, xanchor="left", yanchor="middle",
            font={"size": 8, "color": colour,
                  "family": "Inter, sans-serif"},
        )

        # Title (bold, dark)
        fig.add_annotation(
            x=x - CARD_W / 2 + 0.22, y=y + 0.13,
            text=f"<b>{s['name']}</b>",
            showarrow=False, xanchor="left", yanchor="middle",
            font={"color": "#1f2937", "size": 11.5,
                  "family": "Inter, sans-serif"},
        )

        # Prompt (wrapped, muted)
        wrapped = "<br>".join(textwrap.wrap(s["prompt"], width=32))
        fig.add_annotation(
            x=x - CARD_W / 2 + 0.22, y=y - 0.22,
            text=wrapped,
            showarrow=False, xanchor="left", yanchor="middle",
            font={"color": "#6b7280", "size": 9,
                  "family": "Inter, sans-serif"},
            align="left",
        )

        # Number badge bottom-right — larger and coloured by phase
        badge_x = x + CARD_W / 2 - 0.26
        badge_y = y - CARD_H / 2 + 0.26
        fig.add_shape(
            type="circle",
            x0=badge_x - 0.19, y0=badge_y - 0.19,
            x1=badge_x + 0.19, y1=badge_y + 0.19,
            fillcolor=ACCENT if is_hl else colour,
            line={"width": 0},
        )
        # Subtle inner highlight
        fig.add_shape(
            type="circle",
            x0=badge_x - 0.19, y0=badge_y - 0.19,
            x1=badge_x + 0.19, y1=badge_y + 0.19,
            fillcolor="rgba(255,255,255,0.08)", line={"width": 0},
        )
        fig.add_annotation(
            x=badge_x, y=badge_y,
            text=f"<b>{n}</b>",
            showarrow=False,
            font={"color": "white", "size": 13,
                  "family": "Inter, sans-serif"},
        )

    fig.update_layout(
        xaxis={"visible": False, "range": [-3.9, 3.9], "fixedrange": True},
        yaxis={"visible": False, "range": [-3.1, 3.1],
               "scaleanchor": "x", "fixedrange": True},
        height=720,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        plot_bgcolor="white",
        showlegend=False,
        hovermode=False,
    )
    st.plotly_chart(
        fig, use_container_width=True,
        config={"displayModeBar": False, "staticPlot": False},
    )
# =============================================================================
# Per-step figures
# =============================================================================
def _fig_coverage(df: pd.DataFrame) -> go.Figure:
    """Step 2 — per-generation coverage."""
    d = df[df["generation"].isin(TARGET_GENERATIONS)].copy()
    agg = (
        d.groupby("generation", observed=True)
         .agg(n=("total_price", "size"),
              first=("sale_date", "min"),
              last=("sale_date", "max"))
         .reset_index()
    )
    agg["observed_days"] = (agg["last"] - agg["first"]).dt.days

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[f"Gen {g}" for g in agg["generation"]],
        y=agg["observed_days"],
        marker_color=[PALETTE["blue"], PALETTE["mid"], PALETTE["light"]],
        text=[f"{n:,} sales" for n in agg["n"]],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Observed: %{y} days<br>%{text}<extra></extra>",
    ))
    fig.update_layout(
        height=340,
        title="Observed coverage per generation",
        yaxis_title="Days between first and last sale",
        margin={"l": 60, "r": 30, "t": 60, "b": 40},
        showlegend=False,
    )
    return fig


def _fig_price_transform(df: pd.DataFrame) -> go.Figure:
    """Step 2 — raw vs log1p price distribution."""
    prices = df["total_price"].astype(float).clip(lower=0)
    log_prices = np.log1p(prices)

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Raw price (EUR)", "log1p(price)"))
    fig.add_trace(
        go.Histogram(x=prices, nbinsx=50, marker_color=PALETTE["blue"]),
        row=1, col=1,
    )
    fig.add_trace(
        go.Histogram(x=log_prices, nbinsx=50, marker_color=PALETTE["mid"]),
        row=1, col=2,
    )
    fig.update_layout(
        height=340, showlegend=False,
        title="Why log1p — raw is right-skewed; log1p is near-symmetric",
        margin={"l": 60, "r": 30, "t": 70, "b": 40},
    )
    return fig


def _fig_correlation(df: pd.DataFrame) -> go.Figure:
    """Step 3 — correlation heatmap over numeric features."""
    keep = [
        c for c in (
            "age_months", "log_launch_price", "grade_ord", "storage_gb",
            "ym_idx", "seg_prev_month_median", "seg_roll_3m_median",
            "seg_roll_6m_median", "seg_momentum_3m", "seg_slope_6m",
            "total_price",
        ) if c in df.columns
    ]
    sub = df[keep].select_dtypes("number")
    corr = sub.corr()

    fig = px.imshow(
        corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        aspect="auto", text_auto=".2f",
    )
    fig.update_layout(
        height=520,
        title="Feature correlation — the seg_* family is highly collinear by design",
        margin={"l": 100, "r": 30, "t": 60, "b": 60},
    )
    return fig


def _fig_age_price(df: pd.DataFrame) -> go.Figure:
    """Step 3 — age vs price, one line per generation."""
    d = df[df["generation"].isin(TARGET_GENERATIONS)].copy()
    d["age_bucket"] = (d["age_months"] // 3 * 3).astype("Int64")

    fig = go.Figure()
    for gen in TARGET_GENERATIONS:
        sub = d[d["generation"] == gen]
        if sub.empty:
            continue
        monthly = (sub.groupby("age_bucket", observed=True)["total_price"]
                      .median().reset_index())
        fig.add_trace(go.Scatter(
            x=monthly["age_bucket"], y=monthly["total_price"],
            mode="lines+markers", name=f"Gen {gen}",
        ))
    fig.update_layout(
        height=400,
        title="Median price vs device age — the age→price curve is not the same across generations",
        xaxis_title="Age at sale (months)",
        yaxis_title="Median price (EUR)",
        margin={"l": 60, "r": 30, "t": 60, "b": 40},
    )
    return fig


def _fig_routing_donut(routing: dict) -> go.Figure:
    """Step 4 — model family distribution across routed cells."""
    if not routing:
        return None
    from collections import Counter

    def _fam(v: dict) -> str:
        fam = str(v.get("family", "?"))
        return fam

    counts = Counter(_fam(v) for v in routing.values())
    labels = list(counts.keys())
    values = [counts[k] for k in labels]

    colour_map = {
        "rolling_catboost":        PALETTE["blue"],
        "rolling_catboost_tuned":  PALETTE["light"],
        "rolling_catboost_mono":   "#dc3545",
        "rolling_ridge":           "#f8a5a5",
        "recent_median":           "#3cb371",
        "naive_decay":             "#c0c0c0",
        "NaiveDecay":              "#c0c0c0",
        "RecentMedian":            "#3cb371",
        "RollingTrendRegression":  "#f8a5a5",
        "CatBoost":                PALETTE["blue"],
    }    
    colours = [colour_map.get(lbl, "#888") for lbl in labels]

    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.45,
        marker={"colors": colours},
        textinfo="label+percent", textposition="outside",
        hovertemplate="<b>%{label}</b><br>%{value} cells · %{percent}<extra></extra>",
    ))
    fig.update_layout(
        height=460,
        title=f"Model family routed per cell ({len(routing)} total)",
        margin={"l": 40, "r": 40, "t": 60, "b": 40},
        showlegend=False,
    )
    return fig


def _fig_leaderboard_top(evidence: pd.DataFrame) -> go.Figure:
    """Step 4 — top-N model x population roll-ups by MAE."""
    top = evidence.sort_values("mae").head(15).copy()
    top["label"] = top["population"] + " · " + top["channel"] + " · " + top["family"]

    fig = px.bar(
        top.iloc[::-1], x="mae", y="label", orientation="h",
        color="family", text="mae",
    )
    fig.update_traces(texttemplate="€%{text:.2f}", textposition="outside")
    fig.update_layout(
        height=480,
        title="Top 15 (population × channel × family) by backtest MAE",
        xaxis_title="Mean validation MAE (EUR)",
        yaxis_title="",
        margin={"l": 280, "r": 60, "t": 60, "b": 40},
        legend={"orientation": "h", "y": -0.15},
    )
    return fig


def _fig_drift_signals() -> go.Figure:
    """Step 6 — schematic of the four drift signals and their weights."""
    signals = [
        ("Data (PSI)",       "feature distribution shift",   0.30),
        ("Prediction (KS)",  "predicted price distribution", 0.25),
        ("Concept (RMSE)",   "residual degradation",         0.30),
        ("Quality (novelty)","nulls / cardinality shifts",   0.15),
    ]
    fig = go.Figure(go.Bar(
        x=[w for _, _, w in signals],
        y=[name for name, _, _ in signals],
        orientation="h",
        marker_color=[PALETTE["blue"], PALETTE["mid"],
                      PALETTE["light"], "#bbb"],
        text=[desc for _, desc, _ in signals],
        textposition="inside",
        hovertemplate="<b>%{y}</b><br>%{text}<br>weight %{x:.2f}<extra></extra>",
    ))
    fig.update_layout(
        height=320,
        title="Drift signals — combined by weighted vote",
        xaxis_title="Weight in the combined severity score",
        margin={"l": 180, "r": 40, "t": 60, "b": 40},
        showlegend=False,
    )
    return fig

def _data_flow_diagram() -> None:
    """Vertical pipeline diagram — raw listings through to consumers."""
    import textwrap

    PURPLE = PALETTE["purple"]

    # Uniform tuple shape for every card:
    #   (id, label, subtitle, badge, x, y, w, h, colour)
    cards = [
        # --- data layer ---------------------------------------------------
        ("raw",       "Raw listings",       "as delivered",
         "data/raw/dataset2026.parquet",            0.0,  9.0, 5.6, 0.95, "#1f3a6e"),
        ("interim",   "Interim data",       "cleaned · typed · deduplicated",
         "data/interim/listings.parquet",           0.0,  7.3, 5.6, 0.95, "#1f3a6e"),
        ("features",  "Features · 19 cols", "static → calendar → segment → fallback",
         "data/processed/features.parquet",         0.0,  5.6, 5.6, 0.95, PURPLE),

        # --- model layer --------------------------------------------------
        ("tuning",    "Tuning",             "Optuna + Hyperband per (pop × channel)",
         "data/processed/v2/tuned_params.json",    -1.9,  3.55, 3.4, 1.45, "#f0ad4e"),
        ("training",  "Training",           "train → route → evaluate → promote",
         "models/store_v2/*.joblib",                1.9,  3.55, 3.4, 1.45, "#f0ad4e"),

        # --- registry -----------------------------------------------------
        ("registry",  "MLflow Registry",    "skytek_pricing@production → vN",
         "MLflow tracking server",                  0.0,  1.85, 5.6, 0.95, "#2e7d32"),

        # --- serving ------------------------------------------------------
        ("api",       "FastAPI serving",    "9 endpoints · warm predict ~4 ms",
         "/predict  /forecast  /offer  /health",    0.0,  0.45, 5.6, 0.95, "#2e7d32"),
    ]

    # Consumer fan-out — same 9-element shape (badge and colour filled in)
    consumers = [
        ("streamlit", "Streamlit dashboard", "10 pages",         "", -4.0,  -1.4, 2.1, 0.80, "#6b7280"),
        ("offer",     "Bulk-offer engine",   "Task 2 · policy",  "", -1.35, -1.4, 2.1, 0.80, "#6b7280"),
        ("apps",      "Downstream apps",     "via HTTP API",     "",  1.35, -1.4, 2.1, 0.80, "#6b7280"),
        ("monitor",   "Drift monitoring",    "6-hourly DAG",     "",  4.0,  -1.4, 2.1, 0.80, "#6b7280"),
    ]

    # Edges: (from_id, to_id, style, label)
    edges = [
        ("raw",      "interim",  "solid",  "load.py"),
        ("interim",  "features", "solid",  "preprocess.py"),
        ("features", "tuning",   "solid",  "tune_v2.py"),
        ("features", "training", "solid",  "train_v2.py"),
        ("tuning",   "training", "dashed", "tuned params"),
        ("training", "registry", "solid",  "route · promote"),
        ("registry", "api",      "solid",  "startup"),
    ]
    for cid, *_rest in consumers:
        edges.append(("api", cid, "solid", ""))

    by_id = {c[0]: c for c in cards}
    by_id.update({c[0]: c for c in consumers})

    # ---- helpers ------------------------------------------------------
    def rounded_path(x, y, w, h, r):
        x0, y0 = x - w / 2, y - h / 2
        x1, y1 = x + w / 2, y + h / 2
        return (
            f"M {x0 + r},{y0} "
            f"L {x1 - r},{y0} Q {x1},{y0} {x1},{y0 + r} "
            f"L {x1},{y1 - r} Q {x1},{y1} {x1 - r},{y1} "
            f"L {x0 + r},{y1} Q {x0},{y1} {x0},{y1 - r} "
            f"L {x0},{y0 + r} Q {x0},{y0} {x0 + r},{y0} Z"
        )

    def edge_pt(x, y, w, h, ux, uy, pad=0.03):
        ts = []
        if abs(ux) > 1e-9:
            ts.append((w / 2 + pad) / abs(ux))
        if abs(uy) > 1e-9:
            ts.append((h / 2 + pad) / abs(uy))
        if not ts:
            return x, y
        t = min(ts)
        return x + ux * t, y + uy * t

    fig = go.Figure()

    # Background panel
    fig.add_shape(
        type="rect", x0=-6.2, y0=-2.3, x1=6.2, y1=9.9,
        fillcolor="#fafafd", line={"width": 0}, layer="below",
    )

    # ---- edges --------------------------------------------------------
    for src, dst, style, label in edges:
        s = by_id[src]
        d = by_id[dst]
        sx, sy, sw, sh = s[4], s[5], s[6], s[7]
        dx, dy, dw, dh = d[4], d[5], d[6], d[7]

        ux, uy = dx - sx, dy - sy
        mag = max((ux ** 2 + uy ** 2) ** 0.5, 1e-9)
        ux, uy = ux / mag, uy / mag

        if src == "tuning" and dst == "training":
            x_s, y_s = sx + sw / 2, sy
            x_e, y_e = dx - dw / 2, dy
        else:
            x_s, y_s = edge_pt(sx, sy, sw, sh, ux, uy)
            x_e, y_e = edge_pt(dx, dy, dw, dh, -ux, -uy)

        dashed = (style == "dashed")
        fig.add_annotation(
            x=x_e, y=y_e, ax=x_s, ay=y_s,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=2, arrowsize=1.2,
            arrowwidth=1.5 if dashed else 1.9,
            arrowcolor="#b08ad6" if dashed else "#8b6bb0",
            text="",
        )

        if label:
            mid_x, mid_y = (x_s + x_e) / 2, (y_s + y_e) / 2
            dx_arrow, dy_arrow = x_e - x_s, y_e - y_s
            if abs(dx_arrow) > abs(dy_arrow):
                fig.add_annotation(
                    x=mid_x, y=mid_y + 0.20,
                    text=f"<i>{label}</i>",
                    showarrow=False,
                    font={"color": "#7f7f7f", "size": 9},
                )
            else:
                fig.add_annotation(
                    x=mid_x + 0.15, y=mid_y,
                    text=f"<i>{label}</i>",
                    showarrow=False, xanchor="left", yanchor="middle",
                    font={"color": "#7f7f7f", "size": 9},
                )

    # ---- cards --------------------------------------------------------
    for _cid, label, subtitle, badge, cx, cy, cw, ch, colour in list(by_id.values()):
        fig.add_shape(
            type="path",
            path=rounded_path(cx, cy, cw, ch, 0.14),
            fillcolor="white",
            line={"color": colour, "width": 1.8},
        )
        fig.add_shape(
            type="rect",
            x0=cx - cw / 2 + 0.02, y0=cy - ch / 2 + 0.10,
            x1=cx - cw / 2 + 0.11, y1=cy + ch / 2 - 0.10,
            fillcolor=colour, line={"width": 0},
        )
        fig.add_annotation(
            x=cx - cw / 2 + 0.24, y=cy + 0.22,
            text=f"<b>{label}</b>",
            showarrow=False, xanchor="left", yanchor="middle",
            font={"color": colour, "size": 12},
        )
        wrapped = "<br>".join(textwrap.wrap(subtitle, width=max(16, int(cw * 9))))
        fig.add_annotation(
            x=cx - cw / 2 + 0.24, y=cy - 0.10,
            text=wrapped,
            showarrow=False, xanchor="left", yanchor="middle",
            font={"color": "#555", "size": 9.5}, align="left",
        )
        if badge:
            fig.add_annotation(
                x=cx - cw / 2 + 0.24, y=cy - ch / 2 + 0.18,
                text=badge,
                showarrow=False, xanchor="left", yanchor="middle",
                font={"family": "monospace", "size": 8.5, "color": "#999"},
            )

    # ---- hover layer --------------------------------------------------
    hx, hy, ht = [], [], []
    for _cid, label, subtitle, badge, cx, cy, *_ in list(by_id.values()):
        hx.append(cx)
        hy.append(cy)
        ht.append(
            f"<b>{label}</b><br>{subtitle}"
            + (f"<br><i>{badge}</i>" if badge else "")
        )
    fig.add_trace(go.Scatter(
        x=hx, y=hy, mode="markers",
        marker={"size": 40, "color": "rgba(0,0,0,0)"},
        text=ht, hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    ))

    fig.update_layout(
        xaxis={"visible": False, "range": [-6.3, 6.3], "fixedrange": True},
        yaxis={"visible": False, "range": [-2.4, 10.0],
               "scaleanchor": "x", "fixedrange": True},
        height=880,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        plot_bgcolor="white",
        showlegend=False,
        hovermode="closest",
        title={
            "text": "<b>Data flow — raw listings to consumers</b>",
            "x": 0.02, "xanchor": "left",
            "font": {"size": 16, "color": PURPLE},
        },
    )

    st.plotly_chart(
        fig, use_container_width=True,
        config={"displayModeBar": False},
    )

    st.caption(
        "**Layers**  ·  "
        "🟦 Data ingestion  ·  "
        "🟪 Feature engineering  ·  "
        "🟨 Modelling  ·  "
        "🟩 Registry + serving  ·  "
        "⬜ Downstream consumers.  "
        "Hover any card to see its path."
    )

# =============================================================================
# Views
# =============================================================================
def _view_overview() -> None:
    _hero()
    _hero_stats()
    st.divider()

    # interactive step picker
    step_labels = [f"{s['n']}. {s['name']}" for s in STEPS]
    picked = st.radio(
        "Pick a step to highlight it on the loop",
        options=step_labels,
        horizontal=True,
        label_visibility="collapsed",
        key="loop_step_pick",
    )
    step_num = int(picked.split(".")[0])

    _loop_diagram(highlight=step_num)

    s = next(s for s in STEPS if s["n"] == step_num)
    st.markdown(
        f"""
        <div style="background:#f4f0f9;border-left:4px solid {PALETTE['purple']};
                    padding:1rem 1.25rem;border-radius:6px;margin-top:0.5rem;">
          <div style="font-size:0.85rem;color:#777;text-transform:uppercase;
                      letter-spacing:0.08em;margin-bottom:0.2rem;">
            Step {s['n']} — {s['name']}
          </div>
          <div style="font-size:1rem;color:#333;line-height:1.5;">
            {s['summary']}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "The loop is closed: monitoring detects drift → triggers retraining → "
        "the new model is promoted → serving picks it up → monitoring starts "
        "again on fresher data."
    )


def _walk_business(df) -> None:
    st.markdown(
        "**The two questions this system answers.** Every architectural choice "
        "downstream traces back to one of them."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div style="border:1px solid #e5e5e5;border-radius:8px;
                        padding:1.25rem;height:100%;">
              <div style="color:{PALETTE['purple']};font-size:0.8rem;
                          text-transform:uppercase;letter-spacing:0.08em;">
                Task 1
              </div>
              <div style="font-size:1.15rem;font-weight:600;margin:0.3rem 0 0.6rem;">
                Forward price sheet
              </div>
              <div style="color:#555;line-height:1.5;">
                What can we sell Gen 8 / 10 / 11 devices for in
                <b>October 2026</b>?
              </div>
              <div style="margin-top:0.8rem;color:#777;font-size:0.9rem;">
                Deliverable: point forecast + 80% conformal interval +
                recent-actuals cross-check per (generation × grade × storage ×
                channel) cell.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div style="border:1px solid #e5e5e5;border-radius:8px;
                        padding:1.25rem;height:100%;">
              <div style="color:{PALETTE['purple']};font-size:0.8rem;
                          text-transform:uppercase;letter-spacing:0.08em;">
                Task 2
              </div>
              <div style="font-size:1.15rem;font-weight:600;margin:0.3rem 0 0.6rem;">
                Bulk offer evaluation
              </div>
              <div style="color:#555;line-height:1.5;">
                Should we accept Neptune's <b>€370,000</b> offer for 1,000
                Gen 11 / 128 GB devices (100 A / 300 B / 600 C) for October?
              </div>
              <div style="margin-top:0.8rem;color:#777;font-size:0.9rem;">
                Deliverable: five-reference valuation + recommendation engine
                with a counter band and a binding floor.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _walk_data(df) -> None:
    if df is None:
        st.info("No `features.parquet` found.")
        return
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(_fig_coverage(df), use_container_width=True)
    with c2:
        st.plotly_chart(_fig_price_transform(df), use_container_width=True)

    st.markdown(
        "**Read.** Gen 8 has the deepest history (mid-life observations); "
        "Gen 11 has the shortest and is the most expensive. The raw price is "
        "right-skewed with a handful of premium configs — `log1p` makes the "
        "distribution near-symmetric, which is why the model works in log "
        "space throughout."
    )


def _walk_features(df) -> None:
    if df is None:
        st.info("No `features.parquet` found.")
        return
    st.plotly_chart(_fig_correlation(df), use_container_width=True)
    st.plotly_chart(_fig_age_price(df), use_container_width=True)

    st.markdown(
        "**Read.** The `seg_*` family is highly collinear by design — the "
        "three medians are nested windows over the same underlying series, "
        "and the momentum/slope features are derived from them. For CatBoost "
        "that's fine (trees ignore redundancy); for Ridge the target-encoding "
        "+ regularisation keep the input matrix small and stable. The age "
        "curve differs materially across generations — one reason the router "
        "sometimes picks a generation-specific model over the pooled one."
    )


def _walk_models(df) -> None:
    routing = _load_routing()
    evidence = _load_evidence()
    conformal = _load_conformal()

    c1, c2, c3 = st.columns(3)
    c1.metric("Routed cells", len(routing) or "—")
    c2.metric("Conformal segments", len(conformal) or "—")
    c3.metric("Evidence rows",
              f"{len(evidence):,}" if evidence is not None else "—")

    if routing:
        fig = _fig_routing_donut(routing)
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)

    if evidence is not None and not evidence.empty:
        st.plotly_chart(_fig_leaderboard_top(evidence), use_container_width=True)

    st.markdown(
        "**Read.** The router picks the simplest family within 5% of the "
        "best cell MAE. In practice CatBoost variants win most rich cells; "
        "Ridge wins thin B2C segments; the rule-based baselines establish the "
        "floor. Conformal intervals are keyed by "
        "`(generation, grade, storage, channel)` with a 3-month half-life on "
        "the calibration window."
    )


def _walk_serving(df) -> None:
    endpoints = pd.DataFrame([
        ("GET",  "/health",             "liveness + model version + legacy bundle count"),
        ("POST", "/predict",            "one prediction + conformal interval"),
        ("POST", "/predict/batch",      "batch variant — one round-trip for many rows"),
        ("POST", "/forecast",           "Task 1 — full price sheet with cross-check + status"),
        ("POST", "/offer",              "Task 2 — five-reference valuation + recommendation"),
        ("GET",  "/model-info",         "routing size, model count, q_hat coverage"),
        ("GET",  "/metrics",            "Prometheus exposition (custom gauges)"),
        ("GET",  "/tuning-status",      "checkpoint progress of the tuning sweep"),
        ("GET",  "/tuning-leaderboard", "MLflow leaderboard of tuning studies"),
    ], columns=["Method", "Endpoint", "Purpose"])
    st.dataframe(endpoints, use_container_width=True, hide_index=True)

    st.markdown(
        "**The whole stack.** Eight services on one Docker network, "
        "bootstrapped by a single `make up`. Airflow schedules four DAGs — "
        "`ingestion` (daily), `tuning` (weekly), `training` (weekly + "
        "on-drift), and `inference_monitoring` (every 6h). The API resolves "
        "every model once at startup and holds them in RAM, so warm "
        "prediction latency is ~4 ms."
    )


def _walk_monitoring(df) -> None:
    st.plotly_chart(_fig_drift_signals(), use_container_width=True)

    st.markdown(
        """
        **The loop.** Every 6 hours the monitoring DAG:
        1. Builds paired reference / current windows from the features table.
        2. Runs four drift detectors (data PSI, prediction KS, concept RMSE
           ratio, quality novelty) → one combined severity.
        3. Pushes the severity to Pushgateway so Prometheus and Grafana can
           alert on it.
        4. If combined severity is `critical`, fires the `training` DAG via
           a `TriggerDagRunOperator`. No human in the loop.

        **The safety net.** A critical retrain does not blindly overwrite the
        incumbent model. The `promote` task compares the new routing table's
        median MAE to the previous one; promotion only happens if the
        improvement exceeds `retraining.min_improvement_pct` (2%). If not, the
        previous model stays in production and the drift signal is logged for
        the next data-review cycle.
        """
    )


def _view_walkthrough() -> None:
    st.markdown(
        f'<h2 style="color:{PALETTE["purple"]};">The six steps, walked through</h2>',
        unsafe_allow_html=True,
    )

    df = _load_features()

    step_labels = [f"{s['n']}. {s['name']}" for s in STEPS]
    picked = st.radio(
        "Step", options=step_labels, horizontal=True,
        label_visibility="collapsed", key="walkthrough_step_pick",
    )
    step_num = int(picked.split(".")[0])
    s = next(s for s in STEPS if s["n"] == step_num)

    # Summary header
    st.markdown(
        f"""
        <div style="margin-bottom:0.8rem;">
          <div style="font-size:1.6rem;font-weight:600;color:{PALETTE['purple']};">
            {s['n']}. {s['name']}
          </div>
          <div style="font-size:1rem;color:#666;font-style:italic;">
            {s['prompt']}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(s["summary"])

    # Per-step figures
    if s["key"] == "business":
        _walk_business(df)
    elif s["key"] == "data":
        _walk_data(df)
    elif s["key"] == "features":
        _walk_features(df)
    elif s["key"] == "models":
        _walk_models(df)
    elif s["key"] == "serving":
        _walk_serving(df)
    elif s["key"] == "monitoring":
        _walk_monitoring(df)

    # Deliverable + files + questions
    st.divider()
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(f"**Deliverable.** {s['deliverable']}")
        st.markdown("**Questions this step answers**")
        for q in s["questions"]:
            st.markdown(f"- {q}")
    with c2:
        st.markdown("**Where it lives in the repo**")
        for f in s["files"]:
            st.code(f, language=None)


def _view_implementation() -> None:
    st.markdown(
        f'<h2 style="color:{PALETTE["purple"]};">Where each step lives in the codebase</h2>',
        unsafe_allow_html=True,
    )

    rows = []
    for s in STEPS:
        rows.append({
            "Step":        f"{s['n']}. {s['name']}",
            "Question":    s["prompt"],
            "Deliverable": s["deliverable"],
            "Files":       ", ".join(s["files"]),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("**DAG map** — how the six steps map to Airflow")
    dag_map = pd.DataFrame([
        {"DAG": "ingestion",            "Steps covered": "2, 3", "Schedule": "daily 06:00"},
        {"DAG": "tuning",               "Steps covered": "4",    "Schedule": "weekly Sun 03:00"},
        {"DAG": "training",             "Steps covered": "4, 5", "Schedule": "weekly Mon 04:00 + on-drift"},
        {"DAG": "inference_monitoring", "Steps covered": "6",    "Schedule": "every 6h"},
    ])
    st.dataframe(dag_map, use_container_width=True, hide_index=True)

    st.info(
        "**The loop is closed.** Step 6 (monitoring) triggers step 4 (training) "
        "via a `TriggerDagRunOperator` when drift severity is `critical`. The "
        "promotion gate compares the new routing table's median MAE to the "
        "previous one and only promotes if the improvement exceeds 2%."
    )


# =============================================================================
# Render
# =============================================================================
def render() -> None:
    st.markdown(
        f'<h1 style="color:{PALETTE["purple"]};margin-bottom:0;">Slide Deck</h1>',
        unsafe_allow_html=True,
    )
    st.caption(
        "The six-step data science lifecycle, applied to Skytek Pricing — "
        "each step backed by a live figure from the current run. "
        "Screenshots of any tab drop directly into a write-up."
    )

    tabs = st.tabs(["Overview", "Data flow", "Walkthrough", "Implementation map"])
    with tabs[0]:
        _view_overview()
    with tabs[1]:
        _data_flow_diagram()
    with tabs[2]:
        _view_walkthrough()
    with tabs[3]:
        _view_implementation()