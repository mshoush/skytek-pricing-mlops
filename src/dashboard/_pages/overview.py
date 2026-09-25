"""Overview page."""
import streamlit as st
from lib import api_get


def render() -> None:
    st.header("📊 Overview")

    health = api_get("/health")
    info   = api_get("/model-info")

    c1, c2, c3, c4 = st.columns(4)
    if health:
        c1.metric("API", health.get("status", "?").upper())
        c2.metric(
            "Model loaded",
            "yes" if health.get("model_loaded") else "no",
        )
        c3.metric(
            "Models in production",
            health.get("n_models", 0),
            help="Number of segment models held in memory by the API. "
                 "This is a routing-table ensemble, not a single model.",
        )
        c4.metric(
            "Routing table",
            f"v{health['model_version']}" if health.get("model_version") is not None
            else "—",
            help="Bundle version — bumped once per successful retraining-and-"
                 "promotion cycle. All segment models are replaced atomically.",
        )
    else:
        st.error("API `/health` unreachable — is the stack up?")



    with st.expander("Raw /health"):
        st.json(health or {"error": "unreachable"})

    st.subheader("Model info")
    if info:
        st.json(info)

    st.subheader("Services")
    st.markdown(
        """
| Service     | URL                       |
|-------------|---------------------------|
| Airflow     | http://localhost:8080     |
| MLflow      | http://localhost:5000     |
| FastAPI     | http://localhost:8000/docs|
| Streamlit   | http://localhost:8501     |
| Grafana     | http://localhost:3000     |
| Prometheus  | http://localhost:9090     |
| Pushgateway | http://localhost:9091     |
"""
    )
