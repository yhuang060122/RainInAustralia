import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
import shap
from utils import get_processed_data, get_feature_engineered_artifacts, get_pipeline_ratios


def render_model_interpretation(df: pd.DataFrame, fe_artifacts: dict = None):
    st.header("7. Model Interpretation via SHAP")
    st.markdown("Interpret model decisions on all transformed features using TreeSHAP values.")

    # Shared chronological split (same as stages 4, 5 and 6)
    train_ratio, val_ratio = get_pipeline_ratios()
    if fe_artifacts is None or fe_artifacts.get("split_info", {}).get("train_ratio") != train_ratio:
        fe_artifacts = st.session_state.get("fe_artifacts")
        if fe_artifacts is None or fe_artifacts.get("split_info", {}).get("train_ratio") != train_ratio:
            fe_artifacts = get_feature_engineered_artifacts(df, train_ratio=train_ratio, val_ratio=val_ratio)
            st.session_state["fe_artifacts"] = fe_artifacts

    X_train = fe_artifacts["X_train"]
    X_test = fe_artifacts["X_test"]
    y_train = fe_artifacts["y_train"]
    y_test = fe_artifacts["y_test"]
    feature_names = fe_artifacts["feature_names"]


    # Reuse the model optimized in stage 6 when available; otherwise fall back to a default LightGBM.
    model = st.session_state.get("opt_model")
    if model is not None:
        st.info("Explaining the **LightGBM model optimized in Stage 6** (auto-updates with Stage 6 parameter changes).")
    else:
        st.info("No Stage 6 model snapshot found; using a default LightGBM model for interpretation (visit Stage 6 first to explain the actual optimized model).")

    with st.spinner("Preparing explanation model..."):
        if model is None:
            model = lgb.LGBMClassifier(n_estimators=100, max_depth=6, random_state=42, verbose=-1)
            model.fit(X_train, y_train)

    # Subsample test set for fast SHAP computation
    shap_sample_size = 300
    X_shap = X_test.iloc[:shap_sample_size]

    with st.spinner("Calculating SHAP values..."):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_shap)
        val_to_plot = shap_values[1] if isinstance(shap_values, list) else shap_values

    # 1. Global Feature Importance
    st.subheader("Global Feature Importance (SHAP Beeswarm)")
    fig_summary, _ = plt.subplots(figsize=(9, 5))
    shap.summary_plot(val_to_plot, X_shap, show=False)
    st.pyplot(fig_summary)
    plt.close(fig_summary)

    # 2. Local Sample Attribution
    st.subheader("Local Instance Attribution (Waterfall Plot)")
    sample_idx = st.slider("Select Sample Index from Test Subset:", 0, shap_sample_size - 1, 10)

    expected_val = explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value
    instance_shap = val_to_plot[sample_idx]

    explanation = shap.Explanation(
        values=instance_shap,
        base_values=expected_val,
        data=X_shap.iloc[sample_idx].values,
        feature_names=feature_names,
    )
    fig_wf, _ = plt.subplots(figsize=(9, 5))
    shap.plots.waterfall(explanation, max_display=12, show=False)
    st.pyplot(fig_wf)
    plt.close(fig_wf)
