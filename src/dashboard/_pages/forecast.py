"""October price forecast (Task 1).

Shows predicted October prices per (generation, grade, storage, channel)
and compares them against the historical 30-day mean from the reference
window.
"""
from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from lib import DATA_ROOT, load_dataframe


def _fetch_forecast(month: str) -> pd.DataFrame | None:
    payloads = []
    for gen in (8, 10, 11):
        for grade in ("Grade A", "Grade B", "Grade C"):
            for storage in (128, 256, 512):
                for channel in ("B2B", "B2C"):
                    payloads.append({
                        "generation": gen,
                        "storage_gb": storage,
                        "grade": grade,
                        "customer_type": channel,
                        "month": month,
                    })
    try:
        import requests
        from lib import API_URL, TIMEOUT
        r = requests.post(f"{API_URL}/predict/batch", json=payloads,
                          timeout=max(TIMEOUT, 30))
        r.raise_for_status()
        return pd.DataFrame([
            {
                "generation": p["generation"],
                "grade": p["grade"],
                "storage_gb": p["storage_gb"],
                "channel": p["customer_type"],
                "predicted": round(res["price"], 2),
                "lo": round(res["lo"], 2),
                "hi": round(res["hi"], 2),
                "family": res["model"]["family"],
                "population": res["model"]["population"],
                "flagged": res.get("flagged_for_review", False),
            }
            for p, res in zip(payloads, r.json(), strict=False)
        ])
    except Exception as e:
        st.error(f"Forecast failed: {e}")
        return None


def _historical_stats() -> pd.DataFrame | None:
    """30-day trailing stats per (generation, grade, storage_gb, customer_type)."""
    p = DATA_ROOT / "processed" / "features.parquet"
    if not p.exists():
        return None
    df = load_dataframe(str(p))
    if df is None or df.empty:
        return None
    cutoff = pd.Timestamp(df["sale_date"].max()) - pd.Timedelta(days=30)
    recent = df.loc[df["sale_date"] >= cutoff].copy()
    recent["generation"] = recent["generation"].astype(int)
    recent["grade"] = recent["grade"].astype(str)
    recent["customer_type"] = recent["customer_type"].astype(str)
    grp = (
        recent.groupby(["generation", "grade", "storage_gb", "customer_type"])
              ["total_price"]
              .agg(["mean", "median", "size"])
              .reset_index()
              .rename(columns={
                  "mean": "recent_mean",
                  "median": "recent_median",
                  "size": "recent_n",
              })
    )
    return grp


def render() -> None:
    st.header("📈 October Price Forecast")
    st.caption(
        "Predicted sale price for **October 2026** compared against what the "
        "same segment has actually been selling for over the last 30 days."
    )

    month = st.date_input("Forecast month", value=date(2026, 10, 1))
    month_str = month.isoformat()

    # ---- fetch ---------------------------------------------------------
    with st.spinner("Predicting…"):
        fc = _fetch_forecast(month_str)
    if fc is None or fc.empty:
        return

    hist = _historical_stats()

    # ---- merge ---------------------------------------------------------
    # `fc` from the API uses `channel`; `hist` uses `customer_type`.
    # Normalize `fc` to `customer_type` so both sides agree on the key.
    fc_norm = fc.rename(columns={"channel": "customer_type"})

    if hist is not None and not hist.empty:
        merged = fc_norm.merge(
            hist,
            on=["generation", "grade", "storage_gb", "customer_type"],
            how="left",
        )
        merged["delta"] = merged["predicted"] - merged["recent_mean"]
        merged["delta_pct"] = (merged["delta"] / merged["recent_mean"] * 100).round(1)
    else:
        merged = fc_norm.copy()
        merged["recent_mean"] = None
        merged["recent_median"] = None
        merged["recent_n"] = None
        merged["delta"] = None
        merged["delta_pct"] = None
        st.info("Historical data not available — showing predictions only.")

    # ---- top-level summary --------------------------------------------
    st.subheader("Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Segments forecast", len(merged))
    c2.metric("Mean predicted",    f"€{merged['predicted'].mean():.2f}")
    c3.metric("Median predicted",  f"€{merged['predicted'].median():.2f}")
    if merged["recent_mean"].notna().any():
        avg_delta = merged["delta_pct"].mean()
        c4.metric("Avg Δ vs recent", f"{avg_delta:+.1f}%")

    # ---- filters -------------------------------------------------------
    st.subheader("Predicted vs recent")
    col_g, col_s, col_c = st.columns(3)
    gens_sel = col_g.multiselect("Generations", [8, 10, 11], default=[8, 10, 11])
    stor_sel = col_s.multiselect("Storage (GB)", sorted(fc["storage_gb"].unique()),
                                 default=sorted(fc["storage_gb"].unique()))
    chan_sel = col_c.multiselect("Channel", sorted(fc["channel"].unique()),
                                 default=sorted(fc["channel"].unique()))

    view = merged[
        merged["generation"].isin(gens_sel)
        & merged["storage_gb"].isin(stor_sel)
        & merged["customer_type"].isin(chan_sel)
    ].copy()

    # ---- table ---------------------------------------------------------
    display = view[[
        "generation", "grade", "storage_gb", "customer_type",
        "predicted", "lo", "hi",
        "recent_mean", "recent_n", "delta", "delta_pct",
        "family", "population", "flagged",
    ]].copy()
    display.columns = [
        "Gen", "Grade", "Storage", "Channel",
        "Oct Forecast", "Lo", "Hi",
        "Recent 30d avg", "n recent", "Δ €", "Δ %",
        "Family", "Population", "Flagged",
    ]
    st.dataframe(
        display.style.format({
            "Oct Forecast": "€{:.2f}",
            "Lo": "€{:.2f}",
            "Hi": "€{:.2f}",
            "Recent 30d avg": "€{:.2f}",
            "Δ €": "{:+.2f}",
            "Δ %": "{:+.1f}%",
        }, na_rep="—"),
        use_container_width=True,
        height=420,
    )

    st.download_button(
        "Download forecast CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name=f"forecast_{month_str}.csv",
        mime="text/csv",
    )

    # ---- chart: predicted vs recent by segment ------------------------
    if view["recent_mean"].notna().any():
        st.subheader("Predicted vs recent — bar chart")
        chart_df = view.copy()
        chart_df["label"] = (
            "Gen" + chart_df["generation"].astype(str)
            + " " + chart_df["grade"].str.replace("Grade ", "")
            + " · " + chart_df["storage_gb"].astype(str) + "GB"
            + " · " + chart_df["customer_type"]
        )
        chart_df = chart_df.sort_values(
            ["generation", "grade", "storage_gb", "customer_type"]
        )
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=chart_df["label"], y=chart_df["recent_mean"],
            name="Recent 30d avg", marker_color="#9ec9e2",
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

    # ---- model mix ----------------------------------------------------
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
