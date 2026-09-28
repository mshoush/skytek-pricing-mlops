"""Feature engineering analysis: correlation, age vs price, monthly trends."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from lib import DATA_ROOT, load_dataframe
from plotly.subplots import make_subplots

TARGET_GENERATIONS = [8, 10, 11]


def _load() -> pd.DataFrame | None:
    for p in (DATA_ROOT / "processed" / "features.parquet",
              DATA_ROOT / "interim" / "listings.parquet"):
        if p.exists():
            df = load_dataframe(str(p))
            if df is not None and not df.empty:
                return df
    return None


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------
def _render_correlation(df: pd.DataFrame) -> None:
    num = df.select_dtypes("number")
    if num.shape[1] < 2:
        st.info("Not enough numeric columns.")
        return
    corr = num.corr()
    fig = px.imshow(
        corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
        text_auto=".2f",
    )
    fig.update_layout(height=600,
                      margin={"l": 60, "r": 30, "t": 30, "b": 40})
    st.plotly_chart(fig, use_container_width=True)


def _render_feature_vs_target(df: pd.DataFrame) -> None:
    target = next((c for c in ("total_price", "price", "target")
                   if c in df.columns), None)
    if target is None:
        st.info("No target column found (looked for `total_price`, `price`).")
        return

    num_cols = [c for c in df.select_dtypes("number").columns if c != target]
    if not num_cols:
        st.info("No numeric feature columns.")
        return

    feat = st.selectbox("Feature", num_cols, key="feat_target")
    sample = df.sample(min(2000, len(df)), random_state=0)
    fig = px.scatter(
        sample, x=feat, y=target, opacity=0.35,
        trendline="ols", trendline_color_override="red",
    )
    fig.update_layout(height=460,
                      margin={"l": 60, "r": 30, "t": 30, "b": 40})
    st.plotly_chart(fig, use_container_width=True)


def _render_age_vs_price(df: pd.DataFrame) -> None:
    """Median price vs device age, one line per generation."""
    if "generation" not in df.columns:
        st.info("No `generation` column.")
        return
    age_col = next(
        (c for c in ("months_on_market", "age_at_sale_days") if c in df.columns),
        None,
    )
    if age_col is None:
        st.info("No age feature (`months_on_market` / `age_at_sale_days`).")
        return
    if "total_price" not in df.columns:
        st.info("No `total_price` column.")
        return

    d = df.copy()
    d["generation"] = pd.to_numeric(d["generation"], errors="coerce")
    d = d[d["generation"].isin(TARGET_GENERATIONS)]

    # if we have days, bucket to months
    if age_col == "age_at_sale_days":
        d["age_bucket"] = (d[age_col] / 30.44).round(0).astype("Int64")
        xlabel = "Device age (months since release)"
    else:
        d["age_bucket"] = d[age_col].round(0).astype("Int64")
        xlabel = "Device age (months since release)"

    fig = go.Figure()
    for gen in TARGET_GENERATIONS:
        sub = d[d["generation"] == gen]
        if sub.empty:
            continue
        monthly = (
            sub.groupby("age_bucket", observed=True)["total_price"]
            .median().reset_index()
        )
        fig.add_trace(go.Scatter(
            x=monthly["age_bucket"], y=monthly["total_price"],
            mode="lines+markers", name=f"Gen {gen}",
        ))
    fig.update_layout(
        title="Median price vs device age, per generation",
        xaxis_title=xlabel,
        yaxis_title="Median transaction price (EUR)",
        height=500,
        margin={"l": 60, "r": 30, "t": 60, "b": 40},
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Each generation is observed over a different window. Gen 11 covers "
        "a shorter age span than Gen 8 because its release date is later."
    )


def _render_monthly_trend(df: pd.DataFrame) -> None:
    """Median price per sale month, one line per (generation, channel)."""
    if "sale_date" not in df.columns:
        st.info("No `sale_date` column.")
        return
    if "generation" not in df.columns or "customer_type" not in df.columns:
        st.info("Need `generation` and `customer_type`.")
        return

    d = df.copy()
    d["sale_date"] = pd.to_datetime(d["sale_date"])
    d["sale_month"] = d["sale_date"].dt.to_period("M").dt.to_timestamp()
    if "generation" in d.columns:
        d["generation"] = pd.to_numeric(d["generation"], errors="coerce")

    # last N months
    n_months = st.slider("Months to show", 6, 36, 18, step=3)
    cutoff = d["sale_month"].max() - pd.DateOffset(months=n_months)
    d = d[d["sale_month"] >= cutoff]

    fig = go.Figure()
    for gen in TARGET_GENERATIONS:
        for ct in ("B2B", "B2C"):
            sub = d[(d["generation"] == gen) & (d["customer_type"] == ct)]
            if sub.empty:
                continue
            monthly = (
                sub.groupby("sale_month", observed=True)["total_price"]
                .median().reset_index()
            )
            if monthly.empty:
                continue
            fig.add_trace(go.Scatter(
                x=monthly["sale_month"], y=monthly["total_price"],
                mode="lines+markers", name=f"Gen {gen} {ct}",
            ))
    fig.update_layout(
        title=f"Monthly median price, last {n_months} months",
        xaxis_title="Sale month",
        yaxis_title="Median price (EUR)",
        height=500,
        margin={"l": 60, "r": 30, "t": 60, "b": 40},
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_segment_dynamics(df: pd.DataFrame) -> None:
    """Inspect the two segment-level rolling features over time."""
    cols_present = [
        c for c in ("seg_roll_3m_median", "seg_slope_6m",
                    "recent_price_30d", "recent_volume_30d")
        if c in df.columns
    ]
    if not cols_present:
        st.info("No segment-level rolling features present. "
                "Re-run feature engineering.")
        return

    if "sale_date" not in df.columns:
        st.info("Need `sale_date` to plot features over time.")
        return

    # filter to one segment
    c1, c2, c3, c4 = st.columns(4)
    gen = c1.selectbox("Generation", TARGET_GENERATIONS, key="seg_gen")
    grade_opts = sorted(df["grade"].astype(str).unique()) if "grade" in df.columns else ["Grade A"]
    grade = c2.selectbox("Grade", grade_opts, key="seg_grade")
    storage_opts = sorted(df["storage_gb"].astype(int).unique()) if "storage_gb" in df.columns else [128]
    storage = c3.selectbox("Storage (GB)", storage_opts, key="seg_storage")
    chan_opts = sorted(df["customer_type"].astype(str).unique()) if "customer_type" in df.columns else ["B2B"]
    chan = c4.selectbox("Channel", chan_opts, key="seg_chan")

    d = df.copy()
    d["generation"] = pd.to_numeric(d["generation"], errors="coerce")
    seg = d[
        (d["generation"] == gen)
        & (d["grade"].astype(str) == grade)
        & (d["storage_gb"].astype(int) == storage)
        & (d["customer_type"].astype(str) == chan)
    ].sort_values("sale_date")

    if seg.empty:
        st.info("No rows for that segment.")
        return

    st.caption(f"{len(seg):,} rows in this segment")

        # Split features into two groups by scale.
    #
    # Level features are prices (EUR, range ~0–1500).
    # Trend features are log-price changes (range ~-0.1 to +0.1).
    # Plotting them together on one axis hides the trend entirely —
    # the slope looks like a flat line at zero. Use two y-axes.
    LEVEL_FEATS = [c for c in cols_present if "median" in c or "price" in c or "volume" in c]
    TREND_FEATS = [c for c in cols_present if c not in LEVEL_FEATS]

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Level features — left axis (EUR)
    for col in LEVEL_FEATS:
        fig.add_trace(
            go.Scatter(
                x=seg["sale_date"], y=seg[col],
                mode="markers", name=f"{col} (left, EUR)",
                marker={"size": 5, "opacity": 0.6},
            ),
            secondary_y=False,
        )

    # Trend features — right axis (log-price units)
    for col in TREND_FEATS:
        fig.add_trace(
            go.Scatter(
                x=seg["sale_date"], y=seg[col],
                mode="markers", name=f"{col} (right, log-units)",
                marker={"size": 6, "opacity": 0.7, "symbol": "diamond"},
            ),
            secondary_y=True,
        )

    # Zero reference line for the slope
    if TREND_FEATS:
        fig.add_hline(
            y=0, line_dash="dot", line_color="#bbb", line_width=1,
            secondary_y=True,
        )

    fig.update_yaxes(title_text="Level (EUR)", secondary_y=False)
    fig.update_yaxes(title_text="Trend (log-price change / month)",
                     secondary_y=True, showgrid=False)

    fig.update_layout(
        title=f"Segment features over time — Gen {gen} / {grade} / {storage}GB / {chan}",
        xaxis_title="Sale date",
        height=520,
        margin={"l": 60, "r": 70, "t": 60, "b": 40},
        legend={"orientation": "h", "y": -0.15},
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------
def render() -> None:
    st.header("Feature Analysis")

    df = _load()
    if df is None:
        st.warning("No `features.parquet` or `listings.parquet` found.")
        return

    st.caption(f"{len(df):,} rows × {len(df.columns)} cols")

    tabs = st.tabs([
        "Correlation",
        "Feature vs target",
        "Age vs price",
        "Monthly trend",
        "Segment dynamics",
    ])
    with tabs[0]:
        _render_correlation(df)
    with tabs[1]:
        _render_feature_vs_target(df)
    with tabs[2]:
        _render_age_vs_price(df)
    with tabs[3]:
        _render_monthly_trend(df)
    with tabs[4]:
        _render_segment_dynamics(df)
