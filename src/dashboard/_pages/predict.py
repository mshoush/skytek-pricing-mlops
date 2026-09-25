"""Prediction page."""
from datetime import date

import streamlit as st

from lib import api_post


def render() -> None:
    st.header("💰 Prediction")

    with st.form("predict_form"):
        c1, c2, c3, c4, c5 = st.columns(5)
        generation    = c1.number_input("Generation", 1, 30, 11)
        storage_gb    = c2.selectbox("Storage (GB)", [64, 128, 256, 512, 1024], index=1)
        grade         = c3.selectbox("Grade", ["Grade A", "Grade B", "Grade C"], index=1)
        customer_type = c4.selectbox("Customer", ["B2B", "B2C"], index=0)
        month         = c5.date_input("Month", value=date(2026, 10, 1))

        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        payload = {
            "generation":    int(generation),
            "storage_gb":    int(storage_gb),
            "grade":         grade,
            "customer_type": customer_type,
            "month":         month.isoformat(),
        }
        result, err = api_post("/predict", payload)
        if err:
            st.error(err)
            st.code(str(payload), language="json")
        else:
            cc1, cc2, cc3 = st.columns(3)
            cc1.metric("Price", result.get("price", "—"))
            cc2.metric("Lower", result.get("lo", "—"))
            cc3.metric("Upper", result.get("hi", "—"))
            st.caption(f"Model: {result.get('model', '—')}")
            with st.expander("Raw response"):
                st.json(result)
