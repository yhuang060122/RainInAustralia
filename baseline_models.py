import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import lightgbm as lgb
from utils import get_processed_data


def render_baseline_models(df: pd.DataFrame):
    st.header("5. Baseline Model Benchmarking")
    st.markdown(
        """
        Evaluating multiple classifier families on the **fully preprocessed and engineered dataset** 
        (including IQR capping, cyclical month features, and atmospheric differentials).
        """
    )

    # Fetch processed data from pipeline
    with st.spinner("Preparing engineered datasets..."):
        X_train, X_test, y_train, y_test, feature_names = get_processed_data(df)

    st.write(f"**Training Matrix:** {X_train.shape[0]:,} samples × {X_train.shape[1]} features")
    st.write(f"**Testing Matrix:** {X_test.shape[0]:,} samples × {X_test.shape[1]} features")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
        "LightGBM": lgb.LGBMClassifier(n_estimators=100, random_state=42, verbose=-1)
    }

    results = []
    roc_curves = {}

    with st.spinner("Training baseline classifiers..."):
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_prob = model.predict_proba(X_test)[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)

            roc_auc = roc_auc_score(y_test, y_prob)
            pr_auc = average_precision_score(y_test, y_prob)
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_curves[name] = (fpr, tpr, roc_auc)

            results.append({
                "Model": name,
                "ROC-AUC": f"{roc_auc:.4f}",
                "PR-AUC": f"{pr_auc:.4f}",
                "Accuracy": f"{(y_test == y_pred).mean():.4f}"
            })

    col1, col2 = st.columns([1, 1.2])
    with col1:
        st.subheader("Performance Metrics")
        st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)

    with col2:
        st.subheader("ROC Curves")
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, (fpr, tpr, auc_val) in roc_curves.items():
            ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.6)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Test Set ROC Curves")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)