import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

def render_eda(df: pd.DataFrame):
    st.header("2. Exploratory Data Analysis (EDA)")

    tab1, tab2, tab3 = st.tabs(["Target & Categorical", "Numerical Distributions", "Correlation Matrix"])

    with tab1:
        fig_target = px.pie(
            df, names="RainTomorrow", title="Target Class Balance (RainTomorrow)",
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        st.plotly_chart(fig_target, width='stretch')

        fig_loc = px.histogram(
            df, x="Location", color="RainTomorrow", barmode="group",
            title="Rain Tomorrow Distribution by Station Location"
        )
        st.plotly_chart(fig_loc, width='stretch')

    with tab2:
        # Select 10 key numerical features for the 5x2 grid
        num_cols = [
            "MinTemp", "MaxTemp",
            "Rainfall", "Evaporation",
            "Sunshine", "WindGustSpeed",
            "Humidity9am", "Humidity3pm",
            "Pressure9am", "Pressure3pm"
        ]

        # Keep only existing columns from the dataset (up to 10)
        grid_cols = [c for c in num_cols if c in df.columns][:10]

        # Render in a 5-row x 2-column layout
        for i in range(0, len(grid_cols), 2):
            row_cols = st.columns(2)
            for j, col_name in enumerate(grid_cols[i:i + 2]):
                with row_cols[j]:
                    fig_dist = px.histogram(
                        df,
                        x=col_name,
                        color="RainTomorrow",
                        marginal="box",
                        nbins=35,
                        barmode="overlay",
                        opacity=0.6,
                        title=f"{col_name} vs RainTomorrow",
                        height=340
                    )
                    fig_dist.update_layout(
                        margin=dict(l=15, r=15, t=40, b=15),
                        legend=dict(
                            orientation="h",
                            yanchor="bottom",
                            y=1.02,
                            xanchor="right",
                            x=1,
                            title_text=""
                        ),
                        font=dict(size=11)
                    )
                    st.plotly_chart(fig_dist, width='stretch')

    with tab3:
        corr_matrix = df.select_dtypes(include=[np.number]).corr()
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(corr_matrix, cmap="coolwarm", annot=False, ax=ax)
        st.pyplot(fig)
        plt.close(fig)