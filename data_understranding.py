import streamlit as st
import pandas as pd


def render_data_understanding(df: pd.DataFrame):
    st.header("1. Data Understanding")
    st.markdown(
        """
        - **Target Variable:** `RainTomorrow` (binary: Yes/No)[cite: 1]
        - **Data Source:** Daily meteorological observations compiled across Australian monitoring stations[cite: 1]
        """
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{df.shape[0]:,}")
    col2.metric("Total Features", df.shape[1] - 1)
    col3.metric("Date Range", f"{df['Date'].dt.year.min()} - {df['Date'].dt.year.max()}")
    col4.metric("Positive Rate", f"{(df['RainTomorrow'] == 'Yes').mean():.1%}")

    st.subheader("Raw Data Preview")
    st.dataframe(df.head(10), width='stretch', key="raw_data_preview_table")

    st.subheader("Missing Values & Data Types")

    # Structure summary table without mixed-type transposition
    null_summary = pd.DataFrame({
        "Feature": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Count": df.isnull().sum().values,
        "Missing Ratio (%)": (df.isnull().sum().values / len(df) * 100).round(2)
    })

    st.dataframe(
        null_summary,
        width='stretch',
        hide_index=True,
        key="null_summary_table"
    )