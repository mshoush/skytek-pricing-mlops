"""Raw data explorer with interactive price, coverage, and distribution views."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from lib import DATA_ROOT, find_data_files, load_dataframe
from plotly.subplots import make_subplots

TARGET_GENERATIONS = [8, 10, 11]
COLORS = {
    "generation": "#1f3a6e",
    "grade":      "#5a7bc4",
    "channel":    "#7fa8d8",
}


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------
def _render_overview(df: pd.DataFrame) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Memory", f"{df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    if "sale_date" in df.columns:
        c4.metric("Date range",
                  f"{(df.sale_date.max() - df.sale_date.min()).days} days")


def _render_schema(df: pd.DataFrame) -> None:
    schema = pd.DataFrame({
        "dtype":    df.dtypes.astype(str),
        "non_null": df.notna().sum(),
        "null":     df.isna().sum(),
        "null_%":   (df.isna().mean() * 100).round(2),
        "unique":   df.nunique(),
    })
    st.dataframe(schema, use_container_width=True)


def _render_price_analysis(df: pd.DataFrame) -> None:
    """Box plots: price by generation, grade, and channel."""
    if "total_price" not in df.columns:
        st.info("No `total_price` column.")
        return

    eda = df.copy()
    if "generation" in eda.columns:
        eda = eda[eda["generation"].astype(str).str.replace(".0", "", regex=False)
                  .isin([str(g) for g in TARGET_GENERATIONS])
                  | ~eda["generation"].astype(str).str.isnumeric()]

    # 3-panel subplot
    cols = [c for c in ("generation", "grade", "customer_type") if c in eda.columns]
    if not cols:
        st.info("No generation/grade/channel columns to break down by.")
        return

    titles = {
        "generation":    "Price by generation",
        "grade":         "Price by grade",
        "customer_type": "Price by channel",
    }
    fig = make_subplots(
        rows=1, cols=len(cols),
        subplot_titles=[titles[c] for c in cols],
    )
    for col_idx, dim in enumerate(cols, start=1):
        for v in sorted(eda[dim].astype(str).unique()):
            sub = eda[eda[dim].astype(str) == v]
            if len(sub) < 5:
                continue
            fig.add_trace(
                go.Box(
                    y=sub["total_price"], name=v, boxmean=True,
                    legendgroup=dim, showlegend=True,
                ),
                row=1, col=col_idx,
            )
    fig.update_layout(
        height=460, showlegend=False,
        margin={"l": 60, "r": 30, "t": 60, "b": 40},
        title_text="Price distributions by generation / grade / channel",
    )
    st.plotly_chart(fig, use_container_width=True)

    # interactive cross-tab: mean/median per (gen, channel) with adjustable bins
    st.subheader("Segment pricing table")
    group_cols = [c for c in ("generation", "grade", "storage_gb", "customer_type")
                  if c in eda.columns]
    if group_cols:
        agg = (
            eda.groupby(group_cols, dropna=False, observed=True)["total_price"]
            .agg(["count", "mean", "median", "std", "min", "max"])
            .round(2)
            .reset_index()
        )
        st.dataframe(agg, use_container_width=True, hide_index=True)


def _render_coverage(df: pd.DataFrame) -> None:
    """Per-generation coverage bar chart + table."""
    if "generation" not in df.columns or "sale_date" not in df.columns:
        st.info("Need `generation` and `sale_date` columns.")
        return

    d = df.copy()
    d["generation"] = pd.to_numeric(d["generation"], errors="coerce")
    d = d[d["generation"].isin(TARGET_GENERATIONS)]

    if d.empty:
        st.info("No rows matching target generations.")
        return

    agg = {
        "n_transactions": ("total_price", "size"),
        "first_sale":     ("sale_date", "min"),
        "last_sale":      ("sale_date", "max"),
    }
    if "release_date" in d.columns:
        agg["release_date"] = ("release_date", "min")

    coverage = d.groupby("generation").agg(**agg).reset_index()
    coverage["observed_days"] = (
        coverage["last_sale"] - coverage["first_sale"]
    ).dt.days
    if "release_date" in coverage.columns:
        coverage["months_on_market"] = (
            (coverage["last_sale"] - coverage["release_date"]).dt.days / 30.44
        ).round(1)
    else:
        coverage["months_on_market"] = np.nan

    st.caption(
        "Each generation is observed over a different window. Gen 11's "
        "observed life is much shorter than Gen 8's — pooling trades off "
        "data volume against heterogeneity."
    )
    st.dataframe(coverage, use_container_width=True, hide_index=True)

    fig = px.bar(
        coverage, x="generation", y="observed_days",
        text=coverage["months_on_market"].round(1).astype(str) + " mo",
        title="Observed coverage per generation (days between first and last sale)",
        color="observed_days", color_continuous_scale="Blues",
    )
    fig.update_xaxes(type="category", title="Generation")
    fig.update_yaxes(title="Observed days in dataset")
    fig.update_layout(height=440, coloraxis_showscale=False,
                      margin={"l": 60, "r": 30, "t": 60, "b": 40})
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Transactions per generation × channel")
    if "customer_type" in d.columns:
        cross = (
            d.groupby(["generation", "customer_type"], observed=True)
            .size().reset_index(name="n")
        )
        fig2 = px.bar(
            cross, x="generation", y="n", color="customer_type",
            barmode="group",
            labels={"n": "transactions"},
        )
        fig2.update_xaxes(type="category")
        fig2.update_layout(height=380,
                           margin={"l": 60, "r": 30, "t": 30, "b": 40})
        st.plotly_chart(fig2, use_container_width=True)


def _render_transformation(df: pd.DataFrame) -> None:
    """Raw vs log-price histogram, side by side."""
    if "total_price" not in df.columns:
        st.info("No `total_price` column.")
        return

    prices = df["total_price"].astype(float)
    log_prices = np.log1p(prices.clip(lower=0))

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Raw price (EUR)", "log1p(price)"),
    )
    fig.add_trace(
        go.Histogram(x=prices, nbinsx=60, marker_color="#1f3a6e"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Histogram(x=log_prices, nbinsx=60, marker_color="#5a7bc4"),
        row=1, col=2,
    )
    fig.update_layout(
        height=400, showlegend=False,
        margin={"l": 60, "r": 30, "t": 60, "b": 40},
        title_text="Price distribution — raw and log-transformed",
    )
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.caption("Raw price summary")
        st.dataframe(prices.describe().round(2).to_frame().T,
                     use_container_width=True)
    with c2:
        st.caption("Diagnostics")
        st.metric("Rows with price <= 0", int((prices <= 0).sum()))
        st.metric("Skewness (raw)", f"{prices.skew():.2f}")
        st.metric("Skewness (log)", f"{log_prices.skew():.2f}")


def _render_missing(df: pd.DataFrame) -> None:
    miss = (df.isna().mean() * 100).sort_values(ascending=False)
    miss = miss[miss > 0]
    if miss.empty:
        st.success("No missing values.")
        return
    st.plotly_chart(
        px.bar(x=miss.values, y=miss.index, orientation="h",
               labels={"x": "missing %", "y": ""},
               title="Missing values"),
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------
def render() -> None:
    st.header("Data Explorer")

    files = find_data_files()
    if not files:
        st.warning(f"No data files found under `{DATA_ROOT}`.")
        st.info("Ensure the dashboard service mounts `./data:/app/data:ro`.")
        return

    choice = st.selectbox("Dataset", list(files.keys()))
    df = load_dataframe(str(files[choice]))
    if df is None or df.empty:
        st.error("Could not load dataset.")
        return

    _render_overview(df)
    st.divider()

    tabs = st.tabs([
        "Preview", "Schema", "Price analysis",
        "Coverage", "Transformation", "Missing",
    ])
    with tabs[0]:
        n = st.slider("Rows to preview", 10, min(len(df), 500), 50, step=10)
        st.dataframe(df.head(n), use_container_width=True)
    with tabs[1]:
        _render_schema(df)
    with tabs[2]:
        _render_price_analysis(df)
    with tabs[3]:
        _render_coverage(df)
    with tabs[4]:
        _render_transformation(df)
    with tabs[5]:
        _render_missing(df)
