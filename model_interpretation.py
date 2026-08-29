import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
import shap
from utils import get_processed_data

def render_model_interpretation(df: pd.DataFrame):
    st.header("7. Model Interpretation via SHAP")
    st.markdown("Interpret model decisions on all transformed features using TreeSHAP values.")

    # Load shared preprocessed dataset
    X_train, X_test, y_train, y_test, feature_names = get_processed_data(df)

    # Train model on full engineered feature set
    with st.spinner("Training explanation model..."):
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

    fig_wf, _ = plt.subplots(figsize=(9, 5))
    shap.plots._waterfall.waterfall_legacy(
        expected_val,
        instance_shap,
        feature_names=feature_names,
        max_display=12,
        show=False
    )
    st.pyplot(fig_wf)
    plt.close(fig_wf)