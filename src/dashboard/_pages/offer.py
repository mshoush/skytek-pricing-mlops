
"""Offer evaluation (Task 2).

Interactive version of the Neptune offer:
  €370,000 for 1,000 Gen 11, 128 GB devices — 100 Grade A, 300 Grade B,
  600 Grade C, October delivery.
"""
from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from lib import API_URL, TIMEOUT


NEPTUNE = {
    "customer": "Neptune",
    "generation": 11,
    "storage_gb": 128,
    "channel": "B2B",
    "month": "2026-10-01",
    "offer_total_eur": 370_000,
    "grades": [
        {"grade": "Grade A", "qty": 100},
        {"grade": "Grade B", "qty": 300},
        {"grade": "Grade C", "qty": 600},
    ],
}


def _row_predictions(gen, storage, month, channel, grades):
    payloads = [{
        "generation": gen,
        "storage_gb": storage,
        "grade": g["grade"],
        "customer_type": channel,
        "month": month,
    } for g in grades]

    try:
        r = requests.post(
            f"{API_URL}/predict/batch",
            json=payloads,
            timeout=max(TIMEOUT, 30),
        )
        r.raise_for_status()
        responses = r.json()
    except Exception as e:
        st.error(f"Batch predict failed: {e}")
        return pd.DataFrame()

    rows = []
    for g, res in zip(grades, responses):
        rows.append({
            "grade": g["grade"],
            "qty": g["qty"],
            "unit_predicted": round(res["price"], 2),
            "unit_lo": round(res["lo"], 2),
            "unit_hi": round(res["hi"], 2),
            "subtotal": round(res["price"] * g["qty"], 2),
            "subtotal_lo": round(res["lo"] * g["qty"], 2),
            "subtotal_hi": round(res["hi"] * g["qty"], 2),
            "family": res["model"]["family"],
            "population": res["model"]["population"],
            "channel_used": res["model"]["channel"],
        })
    return pd.DataFrame(rows)


def render() -> None:
    st.header("Offer Evaluation")
    st.caption(
        "Task 2 — evaluate whether to accept a bulk offer. "
        "Defaults to the Neptune scenario; adjust below."
    )

    with st.expander("Offer details", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        gen     = c1.number_input("Generation", 1, 30, NEPTUNE["generation"])
        storage = c2.selectbox(
            "Storage (GB)",
            [64, 128, 256, 512, 1024],
            index=[64, 128, 256, 512, 1024].index(NEPTUNE["storage_gb"]),
        )
        channel = c3.selectbox(
            "Channel", ["B2B", "B2C"],
            index=["B2B", "B2C"].index(NEPTUNE["channel"]),
        )
        month = c4.date_input("Delivery month", value=date(2026, 10, 1))

        st.markdown("**Quantity by grade:**")
        gA, gB, gC = st.columns(3)
        qA = gA.number_input("Grade A qty", 0, 100_000, 100, step=50)
        qB = gB.number_input("Grade B qty", 0, 100_000, 300, step=50)
        qC = gC.number_input("Grade C qty", 0, 100_000, 600, step=50)

        total_qty = qA + qB + qC
        offer_total = st.number_input(
            "Offer price (EUR total)", 0.0, 100_000_000.0,
            float(NEPTUNE["offer_total_eur"]), step=1000.0,
        )

    if total_qty == 0:
        st.warning("Total quantity is 0 — nothing to evaluate.")
        return

    offer_per_unit = offer_total / total_qty

    grades = [g for g in [
        {"grade": "Grade A", "qty": qA},
        {"grade": "Grade B", "qty": qB},
        {"grade": "Grade C", "qty": qC},
    ] if g["qty"] > 0]

    df = _row_predictions(gen, int(storage), month.isoformat(), channel, grades)
    if df.empty:
        return

    predicted_total    = df["subtotal"].sum()
    predicted_total_lo = df["subtotal_lo"].sum()
    predicted_total_hi = df["subtotal_hi"].sum()
    delta              = offer_total - predicted_total
    delta_pct          = (delta / predicted_total * 100) if predicted_total else 0.0

    st.subheader("Decision")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted value", f"EUR {predicted_total:,.0f}")
    c2.metric("Offer total", f"EUR {offer_total:,.0f}")
    c3.metric("Difference", f"EUR {delta:+,.0f}",
              delta=f"{delta_pct:+.1f}%", delta_color="normal")
    c4.metric("Offer per unit", f"EUR {offer_per_unit:.2f}")

    if offer_total >= predicted_total_hi:
        st.success("ACCEPT. Offer exceeds the upper end of the model's CI.")
    elif offer_total >= predicted_total:
        st.success("ACCEPT. Offer is at or above the model's point estimate.")
    elif offer_total >= predicted_total_lo:
        st.warning("NEGOTIATE. Offer is below the point estimate but inside the CI.")
    else:
        st.error("REJECT or counter. Offer is below the lower bound of the CI.")

    st.caption(
        f"Model's 90% CI on the whole bundle: "
        f"EUR {predicted_total_lo:,.0f} - EUR {predicted_total_hi:,.0f}"
    )

    st.subheader("Breakdown by grade")
    disp = df.copy()
    disp["offer_unit"] = offer_per_unit
    disp["delta_unit"] = disp["unit_predicted"] - disp["offer_unit"]
    disp = disp[[
        "grade", "qty", "unit_predicted", "unit_lo", "unit_hi",
        "subtotal", "offer_unit", "delta_unit",
        "family", "population", "channel_used",
    ]]
    disp.columns = [
        "Grade", "Qty", "Unit predicted", "Unit lo", "Unit hi",
        "Subtotal", "Offer unit", "Delta unit",
        "Family", "Population", "Channel",
    ]
    st.dataframe(
        disp.style.format({
            "Unit predicted": "EUR {:.2f}",
            "Unit lo": "EUR {:.2f}",
            "Unit hi": "EUR {:.2f}",
            "Subtotal": "EUR {:,.2f}",
            "Offer unit": "EUR {:.2f}",
            "Delta unit": "{:+.2f}",
        }),
        use_container_width=True,
    )

    st.subheader("Predicted vs offer")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["grade"],
        y=df["unit_predicted"],
        name="Model predicts",
        marker_color="#2f7db8",
        error_y=dict(
            type="data",
            symmetric=False,
            array=(df["unit_hi"] - df["unit_predicted"]).tolist(),
            arrayminus=(df["unit_predicted"] - df["unit_lo"]).tolist(),
            visible=True,
            color="rgba(0,0,0,0.3)",
        ),
    ))
    fig.add_trace(go.Bar(
        x=df["grade"],
        y=[offer_per_unit] * len(df),
        name=f"Neptune offer (EUR {offer_per_unit:.2f}/unit)",
        marker_color="#d68a36",
    ))
    fig.update_layout(
        barmode="group",
        yaxis_title="Unit price (EUR)",
        height=420,
        legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Reasoning")
    winner = df.loc[df["qty"].idxmax(), "grade"] if len(df) else "n/a"
    st.markdown(
        f"**Bundle:** {total_qty:,} x Gen {gen} / {storage} GB - "
        f"{qA} A + {qB} B + {qC} C.\n\n"
        f"**Model's expected revenue if sold individually:** "
        f"EUR {predicted_total:,.0f} "
        f"(90% CI: EUR {predicted_total_lo:,.0f} - EUR {predicted_total_hi:,.0f}).\n\n"
        f"**Offer:** EUR {offer_total:,.0f} -> EUR {offer_per_unit:.2f}/unit.\n\n"
        f"**Difference:** EUR {delta:+,.0f} ({delta_pct:+.1f}%).\n\n"
        f"**Largest volume:** {winner} "
        f"({df['qty'].max()} units) dominates the bundle economics.\n\n"
        f"**Model families used:** "
        f"{', '.join(sorted(df['family'].unique()))}."
    )

    st.subheader("Suggested next steps")
    st.markdown(
        "1. **If accepting:** lock in writing — price, grade mix, delivery "
        "date, payment terms.\n"
        "2. **If negotiating:** target the difference. Counter at the "
        "model's predicted total, or rebalance the grade mix.\n"
        "3. **If rejecting:** propose a lower volume at the same unit price, "
        "or a higher price for the same volume.\n"
        "4. **Regardless:** re-run this evaluation at offer close using a "
        "fresh `data/windows/current.parquet`."
    )

    st.caption(
        "Assumptions: prices are pre-tax, in EUR, from the current production "
        "model; delivery is October 2026; single B2B bulk channel."
    )
