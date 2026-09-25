"""Raw data EDA."""
import pandas as pd
import plotly.express as px
import streamlit as st

from lib import DATA_ROOT, find_data_files, load_dataframe


def render() -> None:
    st.header("🔍 Data Explorer")

    files = find_data_files()
    if not files:
        st.warning("No data files found under `data/`.")
        st.info(
            "Mount the data volume into the dashboard. Add to `docker-compose.yml` "
            "under the `dashboard:` service:\n\n"
            "```yaml\nvolumes:\n  - ./data:/app/data:ro\n```\n\n"
            f"Looking in: `{DATA_ROOT}`"
        )
        return

    choice = st.selectbox("Dataset", list(files.keys()))
    df = load_dataframe(str(files[choice]))
    if df is None or df.empty:
        st.error("Could not load dataset.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Memory", f"{df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

    tab1, tab2, tab3, tab4 = st.tabs(["Preview", "Schema", "Distributions", "Missing"])

    with tab1:
        n = st.slider("Rows to preview", 10, min(len(df), 500), 50, step=10)
        st.dataframe(df.head(n), use_container_width=True)

    with tab2:
        schema = pd.DataFrame(
            {
                "dtype":     df.dtypes.astype(str),
                "non_null":  df.notna().sum(),
                "null":      df.isna().sum(),
                "null_%":    (df.isna().mean() * 100).round(2),
                "unique":    df.nunique(),
            }
        )
        st.dataframe(schema, use_container_width=True)

    with tab3:
        num = df.select_dtypes("number").columns.tolist()
        if not num:
            st.info("No numeric columns.")
        else:
            col = st.selectbox("Column", num, key="dist_col")
            cc1, cc2 = st.columns(2)
            cc1.plotly_chart(
                px.histogram(df, x=col, nbins=50, title=f"{col} — histogram"),
                use_container_width=True,
            )
            cc2.plotly_chart(
                px.box(df, y=col, title=f"{col} — boxplot"),
                use_container_width=True,
            )
            st.caption("Descriptive stats")
            st.dataframe(df[col].describe().to_frame().T, use_container_width=True)

    with tab4:
        miss = (df.isna().mean() * 100).sort_values(ascending=False)
        miss = miss[miss > 0]
        if miss.empty:
            st.success("No missing values 🎉")
        else:
            st.plotly_chart(
                px.bar(
                    x=miss.values, y=miss.index, orientation="h",
                    labels={"x": "missing %", "y": ""},
                    title="Missing values",
                ),
                use_container_width=True,
            )
