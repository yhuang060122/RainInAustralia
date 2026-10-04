import streamlit as st
import pandas as pd
import plotly.express as px
from utils import get_preprocessed_artifacts, get_pipeline_ratios


def render_data_preprocessing(df: pd.DataFrame, prep_artifacts: dict = None):
    st.header("3. Data Preprocessing")

    st.markdown(
        """
        Data preprocessing prepares raw meteorological records for modeling while preventing
        **Data Leakage** by fitting all bounds and imputers strictly on the training partition.

        The output of this stage consists of cleaned, complete, and uncorrupted datasets in their
        original physical units (°C, hPa, %, etc.), which are then directly passed to **Stage 4 (Feature Engineering)**.
        """
    )

    # The slider is the single source of truth for the split ratio — stages 4-7 read the same value.
    train_ratio, val_ratio = get_pipeline_ratios()
    train_ratio = st.slider(
        "Training Set Ratio",
        0.6, 0.9, train_ratio, step=0.05,
        key="prep_split_slider",
        help="Shared with downstream stages. Validation is fixed at 15% of records; the remainder is the test set."
    )

    # Use passed artifacts or fetch them via cached function
    if prep_artifacts is None or prep_artifacts.get("split_info", {}).get("train_ratio") != train_ratio:
        prep_artifacts = get_preprocessed_artifacts(df, train_ratio=train_ratio, val_ratio=val_ratio)

    st.session_state["prep_artifacts"] = prep_artifacts
    si = prep_artifacts["split_info"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Usable Records", f"{si['total']:,}")
    col2.metric("Train Records", f"{si['n_train']:,} ({si['train_ratio']:.0%})")
    col3.metric("Validation Records", f"{si['n_val']:,} ({si['val_ratio']:.0%})")
    col4.metric("Test Records", f"{si['n_test']:,} ({si['test_ratio']:.0%})")

    st.caption(
        f"Train Period: `{si['train_period'][0]}` to `{si['train_period'][1]}` | "
        f"Validation Period: `{si['val_period'][0]}` to `{si['val_period'][1]}` | "
        f"Test Period: `{si['test_period'][0]}` to `{si['test_period'][1]}`"
    )

    num_cols = prep_artifacts["num_cols"]
    cat_cols = prep_artifacts["cat_cols"]

    tab_miss, tab_outlier, tab_preview = st.tabs([
        "1. Missing Values Imputation",
        "2. Outlier Capping (IQR)",
        "3. Preprocessed Clean Data Preview"
    ])

    # ---------------------------------------------------------
    # 1. Handling Missing Values
    # ---------------------------------------------------------
    with tab_miss:
        st.subheader("Missing Value Imputation")
        st.markdown(
            "- **Numerical Features:** Imputed using training set **Median**.\n"
            "- **Categorical Features:** Imputed using training set **Mode** (most frequent)."
        )

        raw_missing = prep_artifacts["train_raw"][num_cols + cat_cols].isnull().sum().values
        impute_values = list(prep_artifacts["num_medians"].round(2).astype(str).values) + list(prep_artifacts["cat_modes"].astype(str).values)
        miss_compare = pd.DataFrame({
            "Feature": num_cols + cat_cols,
            "Raw Missing (Train)": raw_missing,
            "Imputed Missing (Train)": 0,
            "Imputation Value Used": impute_values
        })
        st.dataframe(miss_compare, width='stretch', hide_index=True, key="miss_compare_table")

        st.markdown("##### 📄 Training Data Preview after Imputation:")
        st.caption(
            f"All missing values replaced by median/mode; no NaN remains. Shape: `{prep_artifacts['train_imputed'].shape[0]:,}` rows × `{prep_artifacts['train_imputed'].shape[1]}` columns."
        )
        st.dataframe(prep_artifacts["train_imputed"].head(8), width='stretch', key="imputed_data_preview_table")

    # ---------------------------------------------------------
    # 2. Outlier Handling (IQR Capping / Winsorization)
    # ---------------------------------------------------------
    with tab_outlier:
        st.subheader("Outlier Capping via Interquartile Range (IQR)")
        st.markdown(
            "Values outside $[Q1 - 1.5 \\times IQR, Q3 + 1.5 \\times IQR]$ are capped at boundary thresholds "
            "computed from the training partition only."
        )

        inspect_col = st.selectbox("Select Numeric Feature to Inspect Capping:", num_cols, key="outlier_inspect_col")
        lower_bound, upper_bound = prep_artifacts["cap_bounds"][inspect_col]

        col_b1, col_b2, col_b3 = st.columns(3)
        col_b1.metric("Lower Bound", f"{lower_bound:.2f}")
        col_b2.metric("Median (Q2)", f"{prep_artifacts['train_imputed'][inspect_col].median():.2f}")
        col_b3.metric("Upper Bound", f"{upper_bound:.2f}")

        comp_df = pd.DataFrame({
            "Original": prep_artifacts["train_imputed"][inspect_col],
            "Capped": prep_artifacts["train_capped"][inspect_col]
        })
        fig_outlier = px.box(comp_df, title=f"Before vs After IQR Capping on '{inspect_col}'", height=320)
        st.plotly_chart(fig_outlier, width='stretch')

        st.markdown(f"##### 📄 Sample Values of `{inspect_col}` Before vs After Capping:")
        sample_comp = pd.DataFrame({
            f"{inspect_col} (original imputed)": prep_artifacts["train_imputed"][inspect_col].head(10).values,
            f"{inspect_col} (after IQR capping)": prep_artifacts["train_capped"][inspect_col].head(10).values,
        })
        st.dataframe(sample_comp, width='stretch', key="outlier_sample_comp_table")

        st.markdown("##### 📄 Full Training Data Preview after IQR Capping:")
        st.caption(
            f"All numeric features capped to IQR bounds. Shape: `{prep_artifacts['train_capped'].shape[0]:,}` rows × `{prep_artifacts['train_capped'].shape[1]}` columns."
        )
        st.dataframe(prep_artifacts["train_capped"].head(8), width='stretch', key="capped_data_preview_table")

    # ---------------------------------------------------------
    # 3. Clean Preprocessed Data Preview
    # ---------------------------------------------------------
    with tab_preview:
        st.subheader("Clean Preprocessed Splits Ready for Feature Engineering")
        st.markdown(
            "The data below has been cleaned, imputed, and capped, retaining original physical columns. "
            "Zero missing values remain."
        )

        split_choice = st.radio(
            "Select Dataset Split:",
            ["Train", "Validation", "Test"],
            horizontal=True,
            key="prep_preview_split_radio"
        )
        if split_choice == "Train":
            target_split = prep_artifacts["train_df"]
        elif split_choice == "Validation":
            target_split = prep_artifacts["val_df"]
        else:
            target_split = prep_artifacts["test_df"]

        st.write(
            f"**{split_choice} Shape:** `{target_split.shape[0]:,}` rows × `{target_split.shape[1]}` columns (no missing values, raw physical units preserved)"
        )
        st.dataframe(target_split.head(10), width='stretch', key="clean_prep_preview_table")

    st.success("✅ **Step 3 Output Ready:** Preprocessed data is prepared and automatically forwarded to **Step 4 (Feature Engineering)**.")


