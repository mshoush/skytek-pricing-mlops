"""Models and routing."""
import pandas as pd
import streamlit as st

from lib import api_get, MODELS_ROOT


def render() -> None:
    st.header("🤖 Models & Routing")

    info = api_get("/model-info")
    if not info:
        st.warning("`/model-info` unreachable.")
        return

    c1, c2 = st.columns(2)
    c1.metric("Model name", info.get("model_name", "—"))
    c2.metric("Production version", info.get("model_version", "—"))

    routing = info.get("routing") or info.get("routes") or {}
    if routing:
        rows = []
        for key, val in routing.items():
            if isinstance(val, dict):
                rows.append({"segment": key, **val})
            else:
                rows.append({"segment": key, "model": val})
        st.subheader("Routing table")
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.subheader("Raw model-info")
        st.json(info)

    if MODELS_ROOT.exists():
        files = sorted(MODELS_ROOT.rglob("*"))
        files = [f for f in files if f.is_file()]
        if files:
            st.subheader("Local model artifacts")
            st.dataframe(
                pd.DataFrame(
                    {
                        "path":    [str(f.relative_to(MODELS_ROOT)) for f in files],
                        "size":    [f"{f.stat().st_size:,} B" for f in files],
                    }
                ),
                use_container_width=True,
            )

    st.caption("Full run history: http://localhost:5000")
