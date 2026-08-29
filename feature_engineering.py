import streamlit as st
import pandas as pd
import numpy as np


def render_feature_engineering(df: pd.DataFrame):
    st.header("4. Feature Engineering")

    st.markdown("Derive continuous temporal seasonality and meteorological atmospheric interaction features:")

    demo_fe = df.copy()
    demo_fe["Month"] = demo_fe["Date"].dt.month

    # 1. Cyclical Month Encoding
    demo_fe["Month_Sin"] = np.sin(2 * np.pi * demo_fe["Month"] / 12)
    demo_fe["Month_Cos"] = np.cos(2 * np.pi * demo_fe["Month"] / 12)

    # 2. Meteorological Inter-day Differentials
    demo_fe["Temp_Range"] = demo_fe["MaxTemp"] - demo_fe["MinTemp"]
    demo_fe["Humidity_Diff"] = demo_fe["Humidity9am"] - demo_fe["Humidity3pm"]
    demo_fe["Pressure_Diff"] = demo_fe["Pressure3pm"] - demo_fe["Pressure9am"]

    st.dataframe(
        demo_fe[["Date", "Month", "Month_Sin", "Month_Cos", "Temp_Range", "Humidity_Diff", "Pressure_Diff"]].head(8),
        width='stretch'
    )

    st.markdown(
        """
        - **`Month_Sin` / `Month_Cos`:** Encodes months onto a 2D cyclical plane, preserving continuous distance between December (12) and January (1).
        - **`Temp_Range`:** Diurnal temperature variation (`MaxTemp - MinTemp`), reflecting air mass stability.
        - **`Humidity_Diff` / `Pressure_Diff`:** Intraday changes in humidity and pressure indicating incoming frontal systems.
        """
    )