"""October price forecast (Task 1).

Predicted October prices per (generation, grade, storage, channel) with
30-day recent-actual cross-check. All math is server-side: this page makes
one call to /forecast.
"""
from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from lib import API_URL, TIMEOUT


def _fetch_forecast(month: str) -> pd.DataFrame | None:
    """One POST to /forecast; API handles routing, prediction, cross-check."""
    import requests
    try:
        r = requests.post(
            f"{API_URL}/forecast",
            json={"month": month},
            timeout=max(TIMEOUT, 120),
        )
        r.raise_for_status()
        payload = r.json()
    except Exception as e:
        st.error(f"Forecast failed: {e}")
        return None

    rows = payload.get("rows") or []
    if not rows:
        st.error("Forecast returned no rows.")
        return None

    df = pd.DataFrame(rows)

    # API column → dashboard column
    df = df.rename(columns={
        "appearance":        "grade",
        "point_eur":         "predicted",
        "lower_eur":         "lo",
        "upper_eur":         "hi",
        "recent_median_eur": "recent_mean",
        "flagged_model":     "flagged",
    })

    # Coerce numeric columns — the API may return them as strings, and any
    # nulls would otherwise force the whole column to object dtype.
    for c in ("predicted", "lo", "hi", "recent_mean", "recent_n", "delta_pct"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Downstream code refers to `channel`; keep it as an alias of customer_type
    df["channel"] = df["customer_type"]
    df["recent_median"] = df["recent_mean"]
    df["delta"] = (df["predicted"] - df["recent_mean"]).round(2)

    return df


def render() -> None:
    st.header("📈 October Price Forecast")
    st.caption(
        "Predicted sale price for **October 2026** compared against what the "
        "same segment has actually been selling for over the last 30 days."
    )

    month = st.date_input("Forecast month", value=date(2026, 10, 1))
    month_str = month.isoformat()

    with st.spinner("Predicting…"):
        merged = _fetch_forecast(month_str)
    if merged is None or merged.empty:
        return

    # ---- summary -------------------------------------------------------
    st.subheader("Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Segments forecast", len(merged))
    c2.metric("Mean predicted",    f"€{merged['predicted'].mean():.2f}")
    c3.metric("Median predicted",  f"€{merged['predicted'].median():.2f}")
    if merged["recent_mean"].notna().any():
        avg_delta = merged["delta_pct"].dropna().mean()
        c4.metric("Avg Δ vs recent", f"{avg_delta:+.1f}%")

    # ---- filters -------------------------------------------------------
    st.subheader("Predicted vs recent")
    col_g, col_s, col_c = st.columns(3)
    gens_sel = col_g.multiselect(
        "Generations", sorted(merged["generation"].unique()),
        default=sorted(merged["generation"].unique()),
    )
    stor_sel = col_s.multiselect(
        "Storage (GB)", sorted(merged["storage_gb"].unique()),
        default=sorted(merged["storage_gb"].unique()),
    )
    chan_sel = col_c.multiselect(
        "Channel", sorted(merged["customer_type"].unique()),
        default=sorted(merged["customer_type"].unique()),
    )

    view = merged[
        merged["generation"].isin(gens_sel)
        & merged["storage_gb"].isin(stor_sel)
        & merged["customer_type"].isin(chan_sel)
    ].copy()

    # ---- table ---------------------------------------------------------
    display_cols = [
        "generation", "grade", "storage_gb", "customer_type",
        "predicted", "lo", "hi",
        "recent_mean", "recent_n", "delta", "delta_pct",
        "status", "family", "population", "flagged",
    ]
    display_cols = [c for c in display_cols if c in view.columns]
    display = view[display_cols].copy()
    display.columns = [c.replace("_", " ").title() for c in display_cols]

    fmt = {}
    for col in display.columns:
        if col in ("Predicted", "Lo", "Hi", "Recent Mean"):
            fmt[col] = "€{:.2f}"
        elif col == "Delta":
            fmt[col] = "{:+.2f}"
        elif col == "Delta Pct":
            fmt[col] = "{:+.1f}%"

    st.dataframe(
        display.style.format(fmt, na_rep="—"),
        use_container_width=True,
        height=420,
    )

    st.download_button(
        "Download forecast CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name=f"forecast_{month_str}.csv",
        mime="text/csv",
    )

    # ---- chart ---------------------------------------------------------
    if view["recent_mean"].notna().any():
        st.subheader("Predicted vs recent — bar chart")
        chart_df = view.dropna(subset=["recent_mean"]).copy()
        chart_df["label"] = (
            "Gen" + chart_df["generation"].astype(str)
            + " " + chart_df["grade"].str.replace("Grade ", "", regex=False)
            + " · " + chart_df["storage_gb"].astype(str) + "GB"
            + " · " + chart_df["customer_type"]
        )
        chart_df = chart_df.sort_values(
            ["generation", "grade", "storage_gb", "customer_type"]
        )
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=chart_df["label"], y=chart_df["recent_mean"],
            name="Recent 30d median", marker_color="#9ec9e2",
        ))
        fig.add_trace(go.Bar(
            x=chart_df["label"], y=chart_df["predicted"],
            name="October forecast", marker_color="#2f7db8",
            error_y={
                "type": "data",
                "symmetric": False,
                "array": (chart_df["hi"] - chart_df["predicted"]).tolist(),
                "arrayminus": (chart_df["predicted"] - chart_df["lo"]).tolist(),
                "visible": True, "color": "rgba(0,0,0,0.3)",
            },
        ))
        fig.update_layout(
            barmode="group",
            xaxis_tickangle=-45,
            height=520,
            yaxis_title="Price (€)",
            legend={"orientation": "h", "y": -0.35},
            margin={"b": 180},
        )
        st.plotly_chart(fig, use_container_width=True)

    # ---- model mix -----------------------------------------------------
    st.subheader("Model family used per segment")
    mix = (
        view.groupby("family").size().reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    fig2 = px.pie(mix, names="family", values="count", hole=0.4)
    fig2.update_layout(height=350)
    st.plotly_chart(fig2, use_container_width=True)

    st.caption(
        "Forecast comes from the routing table's chosen model per segment. "
        "Intervals are conformal at the configured coverage."
    )
