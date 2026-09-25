"""Prediction page — single row and CSV batch."""
from __future__ import annotations

from datetime import date
from io import StringIO

import pandas as pd
import requests
import streamlit as st

from lib import API_URL, api_post, TIMEOUT


SAMPLE_CSV = """generation,storage_gb,grade,customer_type,month
11,128,Grade B,B2B,2026-10-01
11,128,Grade A,B2B,2026-10-01
11,128,Grade C,B2B,2026-10-01
10,256,Grade A,B2C,2026-10-01
8,128,Grade B,B2B,2026-10-01
"""


def _single_row_tab() -> None:
    with st.form("predict_form"):
        c1, c2, c3, c4, c5 = st.columns(5)
        generation    = c1.number_input("Generation", 1, 30, 11)
        storage_gb    = c2.selectbox("Storage (GB)", [64, 128, 256, 512, 1024], index=1)
        grade         = c3.selectbox("Grade", ["Grade A", "Grade B", "Grade C"], index=1)
        customer_type = c4.selectbox("Customer", ["B2B", "B2C"], index=0)
        month         = c5.date_input("Month", value=date(2026, 10, 1))
        submitted     = st.form_submit_button("Predict", type="primary")

    if not submitted:
        return

    payload = {
        "generation": int(generation),
        "storage_gb": int(storage_gb),
        "grade": grade,
        "customer_type": customer_type,
        "month": month.isoformat(),
    }
    result, err = api_post("/predict", payload)
    if err:
        st.error(err)
        st.code(str(payload), language="json")
        return

    cc1, cc2, cc3, cc4 = st.columns(4)
    cc1.metric("Price", f"€{result['price']:.2f}")
    cc2.metric("Lower", f"€{result['lo']:.2f}")
    cc3.metric("Upper", f"€{result['hi']:.2f}")
    cc4.metric("Model", result["model"]["family"])

    if result.get("flagged_for_review"):
        st.warning(
            f"⚠️ Flagged for review: predicted €{result['price']:.2f} diverges from "
            f"recent actual €{result.get('recent_actual', 0):.2f}"
        )
    st.caption(
        f"Route: {result['model']['population']} / {result['model']['channel']} / "
        f"{result['model']['family']}   ·   MAE: {result['model'].get('mae', '—')}"
    )
    with st.expander("Raw response"):
        st.json(result)


def _batch_tab() -> None:
    st.caption(
        "Upload a CSV (or paste below) with columns: "
        "`generation, storage_gb, grade, customer_type, month`. "
        "Max 5000 rows per call."
    )

    col_upload, col_paste = st.columns(2)
    with col_upload:
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
    with col_paste:
        pasted = st.text_area("Or paste CSV", value=SAMPLE_CSV, height=180)

    df: pd.DataFrame | None = None
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    elif pasted.strip():
        try:
            df = pd.read_csv(StringIO(pasted))
        except Exception as e:
            st.error(f"Failed to parse CSV: {e}")
            return

    if df is None or df.empty:
        return

    # normalize columns
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"generation", "storage_gb", "grade", "customer_type", "month"}
    missing = required - set(df.columns)
    if missing:
        st.error(f"Missing columns: {sorted(missing)}")
        return

    if len(df) > 5000:
        st.error(f"{len(df)} rows — max 5000 per call. Split the file.")
        return

    st.write(f"Loaded **{len(df):,} rows**. Preview:")
    st.dataframe(df.head(10), use_container_width=True)

    if not st.button("Predict batch", type="primary"):
        return

    # build payloads
    payloads = []
    for _, row in df.iterrows():
        try:
            payloads.append({
                "generation": int(row["generation"]),
                "storage_gb": int(row["storage_gb"]),
                "grade": str(row["grade"]),
                "customer_type": str(row["customer_type"]),
                "month": pd.Timestamp(row["month"]).strftime("%Y-%m-%d"),
            })
        except Exception as e:
            st.error(f"Bad row {_}: {e}")
            return

    with st.spinner(f"Predicting {len(payloads):,} rows…"):
        try:
            r = requests.post(
                f"{API_URL}/predict/batch", json=payloads, timeout=max(TIMEOUT, 30)
            )
            r.raise_for_status()
            results = r.json()
        except Exception as e:
            st.error(f"Batch request failed: {e}")
            return

    out = pd.DataFrame([
        {
            **payloads[i],
            "price": round(res["price"], 2),
            "lo":    round(res["lo"], 2),
            "hi":    round(res["hi"], 2),
            "family": res["model"]["family"],
            "population": res["model"]["population"],
            "channel": res["model"]["channel"],
            "flagged": res.get("flagged_for_review", False),
        }
        for i, res in enumerate(results)
    ])

    st.success(f"Predicted {len(out):,} rows.")
    st.dataframe(out, use_container_width=True)

    # summary metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total (sum)", f"€{out['price'].sum():,.0f}")
    m2.metric("Mean",        f"€{out['price'].mean():.2f}")
    m3.metric("Min",         f"€{out['price'].min():.2f}")
    m4.metric("Max",         f"€{out['price'].max():.2f}")

    if out["flagged"].any():
        st.warning(f"{int(out['flagged'].sum())} rows flagged for review")

    st.download_button(
        "Download predictions CSV",
        data=out.to_csv(index=False).encode("utf-8"),
        file_name="predictions.csv",
        mime="text/csv",
    )


def render() -> None:
    st.header("💰 Prediction")
    tab_single, tab_batch = st.tabs(["Single row", "Batch (CSV)"])
    with tab_single:
        _single_row_tab()
    with tab_batch:
        _batch_tab()
