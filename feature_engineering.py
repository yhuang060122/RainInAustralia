import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
from utils import get_preprocessed_artifacts, get_feature_engineered_artifacts, engineer_features, get_pipeline_ratios


def render_feature_engineering(df: pd.DataFrame, prep_artifacts: dict = None, fe_artifacts: dict = None):
    st.header("4. Feature Engineering")

    st.markdown(
        """
        Feature Engineering enriches the cleaned dataset from **Stage 3 (Data Preprocessing)** by creating
        continuous cyclical seasonality representations, computing physical atmospheric differentials,
        and transforming all features into numerical matrices via One-Hot encoding and standardization.
        """
    )

    # 1. Ensure upstream Preprocessing artifacts exist
    train_ratio, val_ratio = get_pipeline_ratios()
    if prep_artifacts is None or prep_artifacts.get("split_info", {}).get("train_ratio") != train_ratio:
        prep_artifacts = st.session_state.get("prep_artifacts")
        if prep_artifacts is None or prep_artifacts.get("split_info", {}).get("train_ratio") != train_ratio:
            prep_artifacts = get_preprocessed_artifacts(df, train_ratio=train_ratio, val_ratio=val_ratio)
            st.session_state["prep_artifacts"] = prep_artifacts

    # 2. Run feature engineering on the preprocessed data
    if fe_artifacts is None or fe_artifacts.get("split_info", {}).get("train_ratio") != train_ratio:
        fe_artifacts = st.session_state.get("fe_artifacts")
        if fe_artifacts is None or fe_artifacts.get("split_info", {}).get("train_ratio") != train_ratio:
            fe_artifacts = engineer_features(prep_artifacts)
            st.session_state["fe_artifacts"] = fe_artifacts

    # Data Lineage Banner
    si = prep_artifacts["split_info"]
    st.info(
        f"📥 **Data Source:** Consuming clean preprocessed data from **Step 3 (Data Preprocessing)** "
        f"({si['n_train']:,} train / {si['n_val']:,} val / {si['n_test']:,} test records, 0 NaNs)."
    )

    tab_derived, tab_enc, tab_scale, tab_final = st.tabs([
        "1. Derived Domain Features",
        "2. Categorical Encoding",
        "3. Numerical Standardization",
        "4. Final Model-Ready Matrix"
    ])

    # ---------------------------------------------------------
    # 1. Derived Domain & Cyclical Features
    # ---------------------------------------------------------
    with tab_derived:
        st.subheader("1. Atmospheric Differentials & Cyclical Seasonality")
        st.markdown(
            """
            - **`Month_Sin` / `Month_Cos`:** 2D cyclical projection of month, preserving continuity between December and January.
            - **`Temp_Range` (`MaxTemp - MinTemp`):** Diurnal temperature range reflecting cloud cover and air mass stability.
            - **`Humidity_Diff` (`Humidity9am - Humidity3pm`):** Intraday drying/saturation of air.
            - **`Pressure_Diff` (`Pressure3pm - Pressure9am`):** Barometric tendency; drops indicate approaching low-pressure frontal systems.
            """
        )

        unscaled_fe = fe_artifacts["train_fe_unscaled"]
        derived_cols = fe_artifacts["engineered_features"]

        st.markdown("##### 📄 Engineered Features Only:")
        st.dataframe(unscaled_fe[derived_cols].head(8), width='stretch', key="fe_derived_preview_table")

        # Correlation of derived features with target
        st.markdown("**Correlation of Engineered Features with `RainTomorrow`:**")
        y_train = prep_artifacts["y_train"]
        corr_series = unscaled_fe[derived_cols].apply(lambda s: s.corr(y_train)).sort_values()

        fig_corr, ax_corr = plt.subplots(figsize=(7, 2.8))
        ax_corr.barh(corr_series.index, corr_series.values,
                     color=["#EA6668" if v > 0 else "#9BBBF4" for v in corr_series.values])
        ax_corr.axvline(0, color="#1A1B1C", lw=0.8)
        ax_corr.set_xlabel("Correlation with RainTomorrow")
        ax_corr.set_title("Engineered Feature Correlations")
        st.pyplot(fig_corr)
        plt.close(fig_corr)

        st.markdown("##### 📄 Full Training Data after Adding Derived Features:")
        st.caption(
            f"Original physical features preserved plus 5 new engineered features. Shape: `{unscaled_fe.shape[0]:,}` rows × `{unscaled_fe.shape[1]}` columns."
        )
        st.dataframe(unscaled_fe.head(8), width='stretch', key="fe_full_derived_data_table")

    # ---------------------------------------------------------
    # 2. Categorical Encoding
    # ---------------------------------------------------------
    with tab_enc:
        st.subheader("2. Categorical Encoding (Binary Mapping & One-Hot)")
        st.markdown(
            "- `RainToday`: Binary mapped (`Yes` $\\rightarrow$ 1, `No` $\\rightarrow$ 0).\n"
            "- `Location`, `WindGustDir`, `WindDir9am`, `WindDir3pm`: One-Hot Encoded with `drop_first=True`."
        )

        train_encoded = fe_artifacts["train_encoded"]
        st.write(
            f"**Feature Space Expansion:** Expanded from `{len(prep_artifacts['cat_cols'])}` categorical columns "
            f"to `{train_encoded.shape[1]}` encoded features across `{train_encoded.shape[0]:,}` training samples."
        )

        st.markdown("##### 📄 Data Preview after One-Hot Encoding:")
        st.caption(
            f"All categorical variables converted to numeric dummy variables. Shape: `{train_encoded.shape[0]:,}` rows × `{train_encoded.shape[1]}` columns."
        )
        st.dataframe(train_encoded.head(8), width='stretch', key="fe_encoded_preview_table")

    # ---------------------------------------------------------
    # 3. Numerical Scaling
    # ---------------------------------------------------------
    with tab_scale:
        st.subheader("3. Numerical Feature Standardization (StandardScaler)")
        st.markdown(
            "StandardScaler is fit **strictly on the training partition** across all numerical columns "
            "(both original and newly engineered), then applied to validation and test splits."
        )

        all_num_cols = fe_artifacts["all_num_cols"]
        X_train_scaled = fe_artifacts["X_train"]
        scale_stats = pd.DataFrame({
            "Feature": all_num_cols,
            "Mean (Train)": X_train_scaled[all_num_cols].mean().round(3).values,
            "Std (Train)": X_train_scaled[all_num_cols].std().round(3).values,
            "Min (Train)": X_train_scaled[all_num_cols].min().round(3).values,
            "Max (Train)": X_train_scaled[all_num_cols].max().round(3).values
        })
        st.dataframe(scale_stats, width='stretch', hide_index=True, key="fe_scale_stats_table")

        st.markdown("##### 📄 Data Preview after StandardScaler Normalization:")
        st.caption(
            f"Numeric features standardized to mean ≈ 0, variance ≈ 1. Shape: `{X_train_scaled.shape[0]:,}` rows × `{X_train_scaled.shape[1]}` columns."
        )
        st.dataframe(X_train_scaled.head(8), width='stretch', key="fe_scaled_data_preview_table")

    # ---------------------------------------------------------
    # 4. Final Model-Ready Matrix
    # ---------------------------------------------------------
    with tab_final:
        st.subheader("4. Final Model-Ready Feature Matrices")
        c1, c2, c3 = st.columns(3)
        c1.metric("X_train Matrix", f"{fe_artifacts['X_train'].shape[0]:,} × {fe_artifacts['X_train'].shape[1]}")
        c2.metric("X_val Matrix", f"{fe_artifacts['X_val'].shape[0]:,} × {fe_artifacts['X_val'].shape[1]}")
        c3.metric("X_test Matrix", f"{fe_artifacts['X_test'].shape[0]:,} × {fe_artifacts['X_test'].shape[1]}")

        split_sel = st.radio(
            "Select Feature Matrix Split:",
            ["X_train", "X_val", "X_test"],
            horizontal=True,
            key="fe_final_matrix_split_radio"
        )
        if split_sel == "X_train":
            cur_X = fe_artifacts["X_train"]
        elif split_sel == "X_val":
            cur_X = fe_artifacts["X_val"]
        else:
            cur_X = fe_artifacts["X_test"]

        st.markdown(f"##### 📄 Feature Matrix Preview: `{split_sel}`")
        st.caption(f"Sample size: `{cur_X.shape[0]:,}` rows × `{cur_X.shape[1]}` columns (all standardized numeric dummy features, no NaN)")
        st.dataframe(cur_X.head(8), width='stretch', key=f"fe_final_{split_sel}_table")

        st.markdown("##### 🎯 Target Vector $y_{train}$ Preview & Distribution:")
        y_train = fe_artifacts["y_train"]
        pos_count = int((y_train == 1).sum())
        neg_count = int((y_train == 0).sum())
        c_y1, c_y2, c_y3 = st.columns(3)
        c_y1.metric("Positive (Rain = Yes)", f"{pos_count:,} ({pos_count / len(y_train):.1%})")
        c_y2.metric("Negative (Rain = No)", f"{neg_count:,} ({neg_count / len(y_train):.1%})")
        c_y3.metric("Total Samples", f"{len(y_train):,}")

        y_sample = pd.DataFrame({
            "Index": y_train.head(10).index,
            "Label (0/1)": y_train.head(10).values,
            "Meaning": ["Rain (RainTomorrow = Yes)" if v == 1 else "No rain (RainTomorrow = No)" for v in y_train.head(10).values]
        })
        st.dataframe(y_sample, width='stretch', hide_index=True, key="fe_target_y_table")

    st.success(
        f"✅ **Step 4 Output Ready:** Fully engineered dataset with {len(fe_artifacts['feature_names'])} features "
        f"is ready and forwarded to **Step 5 (Baseline Models)**."
    )
