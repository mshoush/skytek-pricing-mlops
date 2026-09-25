"""Drift monitoring."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from lib import DATA_ROOT, load_dataframe


def _psi(a: pd.Series, b: pd.Series, bins: int = 20) -> float:
    a = pd.to_numeric(a, errors="coerce").dropna()
    b = pd.to_numeric(b, errors="coerce").dropna()
    if a.empty or b.empty:
        return float("nan")
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    ac, _ = np.histogram(a, bins=edges)
    bc, _ = np.histogram(b, bins=edges)
    ap = np.clip(ac / max(ac.sum(), 1), 1e-6, None)
    bp = np.clip(bc / max(bc.sum(), 1), 1e-6, None)
    return float(np.sum((ap - bp) * np.log(ap / bp)))


def render() -> None:
    st.header("📈 Drift Monitoring")

    ref_path = DATA_ROOT / "processed" / "features.parquet"
    cur_path = DATA_ROOT / "windows" / "current.parquet"

    if not ref_path.exists():
        st.warning(f"No reference data at `{ref_path}`.")
        return
    if not cur_path.exists():
        st.info(
            f"No current window at `{cur_path}`.\n\n"
            "Generate one with:\n```\nmake drift-demo SCENARIO=covariate_shift\n```"
        )
        return

    ref = load_dataframe(str(ref_path))
    cur = load_dataframe(str(cur_path))
    if ref is None or cur is None:
        st.error("Could not load data.")
        return

    st.caption(f"Reference: {len(ref):,} rows · Current window: {len(cur):,} rows")

    shared = [c for c in ref.columns if c in cur.columns
              and pd.api.types.is_numeric_dtype(ref[c])]
    if not shared:
        st.info("No shared numeric columns.")
        return

    rows = []
    for c in shared:
        rows.append(
            {
                "column":   c,
                "ref_mean": ref[c].mean(),
                "cur_mean": cur[c].mean(),
                "ref_std":  ref[c].std(),
                "cur_std":  cur[c].std(),
                "psi":      _psi(ref[c], cur[c]),
            }
        )
    metrics = pd.DataFrame(rows).sort_values("psi", ascending=False)

    st.subheader("PSI by feature")
    fig = px.bar(
        metrics.head(25), x="psi", y="column", orientation="h",
        color="psi", color_continuous_scale="Reds",
    )
    fig.add_vline(x=0.1, line_dash="dash", line_color="orange")
    fig.add_vline(x=0.2, line_dash="dash", line_color="red")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("PSI < 0.1 stable · 0.1–0.2 warn · > 0.2 drift")

    st.subheader("Distribution comparison")
    feat = st.selectbox("Feature", shared)
    plot_df = pd.DataFrame(
        {
            "value":  pd.concat([ref[feat], cur[feat]], ignore_index=True),
            "source": ["reference"] * len(ref) + ["current"] * len(cur),
        }
    )
    st.plotly_chart(
        px.histogram(plot_df, x="value", color="source",
                     barmode="overlay", nbins=40, opacity=0.7),
        use_container_width=True,
    )

    with st.expander("All PSI metrics"):
        st.dataframe(metrics, use_container_width=True)
