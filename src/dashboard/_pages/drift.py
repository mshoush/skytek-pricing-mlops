"""Drift monitoring — PSI per feature, distribution comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from lib import DATA_ROOT, load_dataframe

# =============================================================================
# PSI thresholds (industry convention, matches Evidently / Fiddler)
# =============================================================================
PSI_STABLE_MAX = 0.10    # below: no meaningful shift
PSI_WARN_MAX   = 0.20    # 0.10–0.20: monitor
                         # above 0.20: meaningful shift

# Help text for each metric shown in the table. Shown via st.expander below.
_METRIC_HELP = {
    "column": "**Feature name.** Which column of the current window is being compared.",
    "ref_mean": (
        "**Reference mean.** Average value of this feature in the reference "
        "window. The reference is either the paired window file "
        "(`windows/reference.parquet`) or, if that is missing, the full "
        "training set (`features.parquet`)."
    ),
    "cur_mean": (
        "**Current mean.** Average value of this feature in the current "
        "window. A large gap from `ref_mean` combined with a high PSI "
        "suggests the underlying population has shifted."
    ),
    "ref_std": (
        "**Reference standard deviation.** Spread of the feature in the "
        "reference. Comparing `ref_std` to `cur_std` tells you whether the "
        "distribution narrowed or widened, not just whether its centre moved."
    ),
    "cur_std": "**Current standard deviation.** See `ref_std` above.",
    "psi": (
        "**Population Stability Index (PSI).** Symmetric measure of how much "
        "a distribution has shifted, computed on 20 quantile-based bins:\n\n"
        "$$\\text{PSI} = \\sum_i (p_i - q_i) \\ln\\frac{p_i}{q_i}$$\n\n"
        "where pi and qi are the fraction of rows in bin i for the "
        "reference and current windows respectively. Interpretation:\n"
        "- **< 0.10** — no meaningful shift\n"
        "- **0.10 – 0.20** — moderate shift, monitor\n"
        "- **> 0.20** — meaningful shift, worth investigating\n\n"
        "PSI is invariant to sample size (it compares proportions, not "
        "counts), which is why it can compare a 2,660-row window against a "
        "1,140-row one."
    ),
}


def _psi(a: pd.Series, b: pd.Series, bins: int = 20) -> float:
    """Population Stability Index between two numeric series.

    Uses 20 quantile-based bins from the reference distribution, so the
    bins are equally populated under the reference — that makes the
    statistic robust to skew and fat tails.
    """
    a = pd.to_numeric(a, errors="coerce").dropna()
    b = pd.to_numeric(b, errors="coerce").dropna()
    if a.empty or b.empty:
        return float("nan")

    # Bin edges from the reference quantiles (equal-frequency under ref)
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0

    ac, _ = np.histogram(a, bins=edges)
    bc, _ = np.histogram(b, bins=edges)
    ap = np.clip(ac / max(ac.sum(), 1), 1e-6, None)
    bp = np.clip(bc / max(bc.sum(), 1), 1e-6, None)
    return float(np.sum((ap - bp) * np.log(ap / bp)))


# =============================================================================
# Render
# =============================================================================
def render() -> None:
    st.header("📊 Drift Monitoring")

    # ---- 0. What this page does ----------------------------------------
    with st.expander("What is drift, and what does this page check?", expanded=False):
        st.markdown(
            """
            **Drift** is the phenomenon where the statistical properties of the
            data a model sees *in production* stop matching the data it was
            trained and calibrated on. When drift is severe enough, the model's
            predictions become unreliable — but they don't fail loudly. They
            just get gradually worse.

            This page compares a **reference window** (what the model was
            trained / calibrated on) against a **current window** (the most
            recent production data), and reports a **PSI score** per feature.
            High PSI on a feature the model depends on is a signal to retrain
            or investigate.

            **Which windows are compared:**
            - Reference: `data/windows/reference.parquet` (the paired window
              shipped with the current snapshot), or `features.parquet` if
              the paired window is missing.
            - Current: `data/windows/current.parquet`.

            Generate both with `make drift-demo SCENARIO=covariate_shift`.
            """
        )

    # ---- 1. Resolve paths ----------------------------------------------
    cur_path    = DATA_ROOT / "windows" / "current.parquet"
    ref_window  = DATA_ROOT / "windows" / "reference.parquet"
    ref_features = DATA_ROOT / "processed" / "features.parquet"

    if ref_window.exists():
        ref_path  = ref_window
        ref_label = "reference window"
    elif ref_features.exists():
        ref_path  = ref_features
        ref_label = "training data (features.parquet)"
    else:
        st.warning(
            f"No reference data found at `{ref_window}` or `{ref_features}`.\n\n"
            "Generate the paired window with:\n"
            "```\nmake drift-demo SCENARIO=covariate_shift\n```"
        )
        return

    if not cur_path.exists():
        st.info(
            f"No current window at `{cur_path}`.\n\n"
            "Generate one with:\n```\nmake drift-demo SCENARIO=covariate_shift\n```"
        )
        return

    # ---- 2. Load -------------------------------------------------------
    ref = load_dataframe(str(ref_path))
    cur = load_dataframe(str(cur_path))
    if ref is None or cur is None:
        st.error("Could not load data.")
        return

    st.caption(
        f"Reference ({ref_label}): {len(ref):,} rows  ·  "
        f"Current window: {len(cur):,} rows"
    )

    # ---- 3. Compute PSI per shared numeric column ----------------------
    shared = [
        c for c in ref.columns
        if c in cur.columns and pd.api.types.is_numeric_dtype(ref[c])
    ]
    if not shared:
        st.info("No shared numeric columns.")
        return

    rows = []
    for c in shared:
        rows.append({
            "column":   c,
            "ref_mean": ref[c].mean(),
            "cur_mean": cur[c].mean(),
            "ref_std":  ref[c].std(),
            "cur_std":  cur[c].std(),
            "psi":      _psi(ref[c], cur[c]),
        })
    metrics = pd.DataFrame(rows).sort_values("psi", ascending=False)

    # ---- 4. Summary metrics -------------------------------------------
    n_drift = int((metrics["psi"] > PSI_WARN_MAX).sum())
    n_warn  = int(((metrics["psi"] > PSI_STABLE_MAX) &
                   (metrics["psi"] <= PSI_WARN_MAX)).sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("Features tracked",     len(metrics))
    c2.metric("⚠️  Warn (0.10–0.20)", n_warn)
    c3.metric("🔴 Drift (> 0.20)",    n_drift)

    # ---- 5. PSI bar chart ----------------------------------------------
    st.subheader("Population Stability Index by feature")
    st.caption(
        "PSI compares the distribution of each feature between the two "
        "windows. It is scale-free and sample-size-invariant, so it works "
        "even when the windows have very different row counts."
    )

    fig = px.bar(
        metrics.head(25), x="psi", y="column", orientation="h",
        color="psi", color_continuous_scale="Reds",
        labels={"psi": "PSI", "column": ""},
    )
    fig.add_vline(x=PSI_STABLE_MAX, line_dash="dash", line_color="orange",
                  annotation_text="warn (0.10)", annotation_position="top")
    fig.add_vline(x=PSI_WARN_MAX, line_dash="dash", line_color="red",
                  annotation_text="drift (0.20)", annotation_position="top")
    fig.update_layout(height=max(300, 24 * len(metrics.head(25))),
                      margin={"l": 180, "r": 40, "t": 40, "b": 40})
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "**PSI < 0.10** stable  ·  "
        "**0.10–0.20** warn  ·  "
        "**> 0.20** drift"
    )

    # ---- 6. Distribution comparison ------------------------------------
    st.subheader("Distribution comparison")
    st.caption(
        "Overlay of the two windows for a single feature. Use this to see "
        "**what** the shift looks like — a mean shift, a variance change, "
        "or a new tail — not just that PSI flagged it."
    )

    feat = st.selectbox("Feature", shared, key="drift_feat")
    plot_df = pd.DataFrame({
        "value":  pd.concat([ref[feat], cur[feat]], ignore_index=True),
        "source": [ref_label] * len(ref) + ["current window"] * len(cur),
    })
    fig2 = px.histogram(
        plot_df, x="value", color="source",
        barmode="overlay", nbins=40, opacity=0.65,
        labels={"value": feat, "source": ""},
    )
    fig2.update_layout(height=420,
                       margin={"l": 60, "r": 30, "t": 30, "b": 40},
                       legend={"orientation": "h", "y": -0.15})
    st.plotly_chart(fig2, use_container_width=True)

    # ---- 7. Full metrics table -----------------------------------------
    with st.expander("Full metrics table (all features)", expanded=False):
        st.dataframe(
            metrics.style.format({
                "ref_mean": "{:.3f}",
                "cur_mean": "{:.3f}",
                "ref_std":  "{:.3f}",
                "cur_std":  "{:.3f}",
                "psi":      "{:.4f}",
            }, na_rep="—"),
            use_container_width=True,
        )

    # ---- 8. Metric definitions -----------------------------------------
    with st.expander("What does each metric mean?", expanded=False):
        st.markdown(
            "**Columns in the metrics table**\n\n"
            + "\n\n".join(f"- {txt}" for txt in _METRIC_HELP.values())
            + "\n\n"
            "**Why these thresholds?**  \n"
            "The PSI thresholds (0.10 / 0.20) come from the credit-risk "
            "literature and are the industry convention for tabular models. "
            "Below 0.10 the shift is not meaningful; above 0.20 the "
            "distribution has moved enough that a model trained on the "
            "reference data is likely to under-perform. In between, it is "
            "worth watching but not necessarily acting on."
        )
