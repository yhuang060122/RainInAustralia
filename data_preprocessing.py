import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler, RobustScaler


def render_data_preprocessing(df: pd.DataFrame):
    st.header("3. Data Preprocessing")

    st.markdown(
        """
        Data preprocessing prepares raw meteorological records for modeling while preventing 
        **Data Leakage** by fitting all scalers, bounds, and imputers strictly on the training partition.
        """
    )

    # ---------------------------------------------------------
    # 1. Target Cleaning & Chronological Split
    # ---------------------------------------------------------
    st.subheader("Step 1: Target Cleaning & Chronological Splitting")

    clean_df = df.dropna(subset=["RainTomorrow"]).copy()
    clean_df["RainTomorrow"] = (clean_df["RainTomorrow"] == "Yes").astype(int)
    clean_df = clean_df.sort_values("Date").reset_index(drop=True)

    train_ratio = st.slider("Training Set Ratio", 0.6, 0.9, 0.8, step=0.05, key="prep_split_slider")
    split_idx = int(len(clean_df) * train_ratio)

    train_df = clean_df.iloc[:split_idx].copy()
    test_df = clean_df.iloc[split_idx:].copy()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Usable Records", f"{len(clean_df):,}")
    col2.metric("Train Records", f"{len(train_df):,} ({train_ratio:.0%})")
    col3.metric("Test Records", f"{len(test_df):,} ({1 - train_ratio:.0%})")

    st.caption(
        f"Train Period: `{train_df['Date'].dt.date.min()}` to `{train_df['Date'].dt.date.max()}` | Test Period: `{test_df['Date'].dt.date.min()}` to `{test_df['Date'].dt.date.max()}`[cite: 1]")

    # Identify column types
    exclude_cols = ["Date", "RainTomorrow"]
    num_cols = [c for c in clean_df.select_dtypes(include=[np.number]).columns if c not in exclude_cols]
    cat_cols = [c for c in clean_df.select_dtypes(include=["object"]).columns if c not in exclude_cols]

    tab_miss, tab_outlier, tab_enc, tab_scale = st.tabs([
        "1. Missing Values",
        "2. Outlier Capping (IQR)",
        "3. Categorical Encoding",
        "4. Numerical Scaling"
    ])

    # ---------------------------------------------------------
    # 2. Handling Missing Values
    # ---------------------------------------------------------
    with tab_miss:
        st.subheader("Missing Value Imputation")
        st.markdown(
            "- **Numerical Features:** Imputed using training set **Median**.\n- **Categorical Features:** Imputed using training set **Mode** (most frequent).")

        # Calculate imputation statistics strictly from train_df
        num_impute_vals = train_df[num_cols].median()
        cat_impute_vals = train_df[cat_cols].mode().iloc[0]

        # Apply imputation
        train_imputed = train_df.copy()
        test_imputed = test_df.copy()

        train_imputed[num_cols] = train_imputed[num_cols].fillna(num_impute_vals)
        test_imputed[num_cols] = test_imputed[num_cols].fillna(num_impute_vals)

        train_imputed[cat_cols] = train_imputed[cat_cols].fillna(cat_impute_vals)
        test_imputed[cat_cols] = test_imputed[cat_cols].fillna(cat_impute_vals)

        miss_compare = pd.DataFrame({
            "Feature": num_cols + cat_cols,
            "Raw Missing (Train)": train_df[num_cols + cat_cols].isnull().sum().values,
            "Imputed Missing (Train)": train_imputed[num_cols + cat_cols].isnull().sum().values,
            "Imputation Value Used": list(num_impute_vals.round(2).values) + list(cat_impute_vals.values)
        })
        st.dataframe(miss_compare, width='stretch', hide_index=True, key="miss_compare_table")

    # ---------------------------------------------------------
    # 3. Outlier Handling (IQR Capping / Winsorization)
    # ---------------------------------------------------------
    with tab_outlier:
        st.subheader("Outlier Capping via Interquartile Range (IQR)")
        st.markdown(
            "Values outside $[Q1 - 1.5 \\times IQR, Q3 + 1.5 \\times IQR]$ are capped at boundary thresholds computed from the training partition.")

        inspect_col = st.selectbox("Select Numeric Feature to Inspect Capping:", num_cols, key="outlier_inspect_col")

        # Compute IQR thresholds on train set
        q1 = train_imputed[inspect_col].quantile(0.25)
        q3 = train_imputed[inspect_col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        col_b1, col_b2, col_b3 = st.columns(3)
        col_b1.metric("Lower Bound", f"{lower_bound:.2f}")
        col_b2.metric("Median (Q2)", f"{train_imputed[inspect_col].median():.2f}")
        col_b3.metric("Upper Bound", f"{upper_bound:.2f}")

        # Apply Capping
        train_capped = train_imputed.copy()
        test_capped = test_imputed.copy()

        for col in num_cols:
            q_1 = train_imputed[col].quantile(0.25)
            q_3 = train_imputed[col].quantile(0.75)
            iqr_val = q_3 - q_1
            l_bound = q_1 - 1.5 * iqr_val
            u_bound = q_3 + 1.5 * iqr_val
            train_capped[col] = np.clip(train_imputed[col], l_bound, u_bound)
            test_capped[col] = np.clip(test_imputed[col], l_bound, u_bound)

        # Plot before vs after capping
        comp_df = pd.DataFrame({
            "Original": train_imputed[inspect_col],
            "Capped": train_capped[inspect_col]
        })
        fig_outlier = px.box(comp_df, title=f"Before vs After IQR Capping on '{inspect_col}'", height=320)
        st.plotly_chart(fig_outlier, width='stretch')

    # ---------------------------------------------------------
    # 4. Categorical Variable Encoding
    # ---------------------------------------------------------
    with tab_enc:
        st.subheader("Categorical Encoding (One-Hot & Binary Mapping)")
        st.markdown(
            "- `RainToday`: Binary encoded (`Yes` $\\rightarrow$ 1, `No` $\\rightarrow$ 0).\n- `WindGustDir`, `WindDir9am`, `WindDir3pm`, `Location`: One-Hot Encoded.")

        # RainToday Binary Map
        train_encoded = train_capped.copy()
        test_encoded = test_capped.copy()

        if "RainToday" in train_encoded.columns:
            train_encoded["RainToday"] = (train_encoded["RainToday"] == "Yes").astype(int)
            test_encoded["RainToday"] = (test_encoded["RainToday"] == "Yes").astype(int)
            cat_cols_to_ohe = [c for c in cat_cols if c != "RainToday"]
        else:
            cat_cols_to_ohe = cat_cols

        # One-Hot Encoding
        train_encoded = pd.get_dummies(train_encoded, columns=cat_cols_to_ohe, drop_first=True)
        test_encoded = pd.get_dummies(test_encoded, columns=cat_cols_to_ohe, drop_first=True)

        # Align test columns with train columns to handle missing dummy levels
        test_encoded = test_encoded.reindex(columns=train_encoded.columns, fill_value=0)

        st.write(
            f"**Shape after Encoding:** {train_encoded.shape[1]} features (from {train_capped.shape[1]} original columns).")
        st.dataframe(train_encoded.drop(columns=["Date"]).head(5), width='stretch',
                     key="encoded_preview_table")

    # ---------------------------------------------------------
    # 5. Numerical Variable Scaling
    # ---------------------------------------------------------
    with tab_scale:
        st.subheader("Numerical Feature Standardization")
        scaler_choice = st.radio("Select Scaling Method:", ["StandardScaler (Z-Score)", "RobustScaler (Median/IQR)"],
                                 horizontal=True, key="scaler_choice")

        scaler = StandardScaler() if "Standard" in scaler_choice else RobustScaler()

        train_scaled = train_encoded.copy()
        test_scaled = test_encoded.copy()

        # Fit on train, transform on train and test
        train_scaled[num_cols] = scaler.fit_transform(train_encoded[num_cols])
        test_scaled[num_cols] = scaler.transform(test_encoded[num_cols])

        st.write("**Scaled Feature Distributions (Mean $\\approx 0$, Std $\\approx 1$):**")
        scale_stats = pd.DataFrame({
            "Feature": num_cols,
            "Mean (Train)": train_scaled[num_cols].mean().round(3).values,
            "Std (Train)": train_scaled[num_cols].std().round(3).values,
            "Min (Train)": train_scaled[num_cols].min().round(3).values,
            "Max (Train)": train_scaled[num_cols].max().round(3).values
        })
        st.dataframe(scale_stats, width='stretch', hide_index=True, key="scale_stats_table")