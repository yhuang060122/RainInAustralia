import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score
import lightgbm as lgb
from utils import get_processed_data

def render_model_optimization(df: pd.DataFrame):
    st.header("6. Model Optimization & Decision Thresholds")
    st.markdown("Fine-tune LightGBM hyperparameters and adjust decision thresholds to optimize for class imbalance[cite: 1].")

    # Load shared preprocessed dataset
    X_train, X_test, y_train, y_test, _ = get_processed_data(df)

    col_tune1, col_tune2 = st.columns(2)
    with col_tune1:
        n_estimators = st.slider("Number of Trees (n_estimators)", 50, 400, 150, step=50)
        learning_rate = st.slider("Learning Rate", 0.01, 0.20, 0.05, step=0.01)
        max_depth = st.slider("Max Tree Depth", 3, 15, 6)
    with col_tune2:
        class_weight = st.selectbox("Class Weight Balance", ["None", "balanced"])
        decision_threshold = st.slider("Decision Probability Threshold", 0.10, 0.90, 0.35, step=0.05)
        num_leaves = st.slider("Max Leaves per Tree", 15, 127, 31)

    opt_model = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        num_leaves=num_leaves,
        class_weight=None if class_weight == "None" else "balanced",
        random_state=42,
        verbose=-1
    )

    with st.spinner("Fitting optimized LightGBM model..."):
        opt_model.fit(X_train, y_train)
        y_probs = opt_model.predict_proba(X_test)[:, 1]
        y_pred = (y_probs >= decision_threshold).astype(int)

    # Metrics Summary
    roc_auc = roc_auc_score(y_test, y_probs)
    pr_auc = average_precision_score(y_test, y_probs)

    m1, m2, m3 = st.columns(3)
    m1.metric("ROC-AUC", f"{roc_auc:.4f}")
    m2.metric("PR-AUC", f"{pr_auc:.4f}")
    m3.metric("Selected Threshold", f"{decision_threshold:.2f}")

    # Confusion Matrix & Classification Report
    col_metric1, col_metric2 = st.columns(2)
    with col_metric1:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["Pred No", "Pred Yes"], yticklabels=["Actual No", "Actual Yes"], ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    with col_metric2:
        st.subheader("Classification Report")
        report = classification_report(y_test, y_pred, output_dict=True)
        st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)