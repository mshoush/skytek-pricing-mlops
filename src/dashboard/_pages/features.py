"""Feature analysis."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from lib import DATA_ROOT, load_dataframe


def render() -> None:
    st.header("🧪 Feature Analysis")

    candidates = [
        DATA_ROOT / "processed" / "features.parquet",
        DATA_ROOT / "interim" / "listings.parquet",
    ]
    paths = [str(p) for p in candidates if p.exists()]
    if not paths:
        st.warning("No `features.parquet` or `listings.parquet` found.")
        return

    choice = st.selectbox("Dataset", paths)
    df = load_dataframe(choice)
    if df is None or df.empty:
        st.error("Could not load dataset.")
        return

    st.caption(f"{len(df):,} rows × {len(df.columns)} cols")

    num = df.select_dtypes("number")
    if len(num.columns) >= 2:
        st.subheader("Correlation matrix")
        corr = num.corr(numeric_only=True)
        fig = px.imshow(
            corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto"
        )
        st.plotly_chart(fig, use_container_width=True)

    target_candidates = ["price", "target", "y", "log_price"]
    target = next((c for c in target_candidates if c in df.columns), None)

    st.subheader("Feature vs target")
    if not target:
        st.info(f"No target column found (looked for {target_candidates}).")
        return

    features = [c for c in num.columns if c != target]
    if not features:
        st.info("No numeric feature columns.")
        return

    feat = st.selectbox("Feature", features)
    sample = df.sample(min(2000, len(df)), random_state=0)
    st.plotly_chart(
        px.scatter(sample, x=feat, y=target, opacity=0.4, trendline="ols"),
        use_container_width=True,
    )
