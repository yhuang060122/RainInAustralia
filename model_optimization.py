import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score
import lightgbm as lgb
from utils import get_processed_data, get_feature_engineered_artifacts, get_pipeline_ratios


def render_model_optimization(df: pd.DataFrame, fe_artifacts: dict = None):
    st.header("6. Model Optimization & Decision Thresholds")
    st.markdown(
        "Fine-tune LightGBM hyperparameters and the decision threshold **on the validation set**, "
        "then run a one-shot evaluation on the test set for an unbiased final estimate "
        "(the test set is never used for tuning)."
    )

    # Shared chronological split (same as stages 4, 5 and 7)
    train_ratio, val_ratio = get_pipeline_ratios()
    if fe_artifacts is None or fe_artifacts.get("split_info", {}).get("train_ratio") != train_ratio:
        fe_artifacts = st.session_state.get("fe_artifacts")
        if fe_artifacts is None or fe_artifacts.get("split_info", {}).get("train_ratio") != train_ratio:
            fe_artifacts = get_feature_engineered_artifacts(df, train_ratio=train_ratio, val_ratio=val_ratio)
            st.session_state["fe_artifacts"] = fe_artifacts

    X_train = fe_artifacts["X_train"]
    X_val = fe_artifacts["X_val"]
    X_test = fe_artifacts["X_test"]
    y_train = fe_artifacts["y_train"]
    y_val = fe_artifacts["y_val"]
    y_test = fe_artifacts["y_test"]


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

    with st.spinner("Fitting optimized LightGBM model (train)..."):
        opt_model.fit(X_train, y_train)
        y_val_probs = opt_model.predict_proba(X_val)[:, 1]
        y_val_pred = (y_val_probs >= decision_threshold).astype(int)

    # Share the fitted model with the SHAP stage so interpretation matches the optimized model.
    st.session_state["opt_model"] = opt_model
    current_params = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "num_leaves": num_leaves,
        "class_weight": class_weight,
        "threshold": decision_threshold,
    }

    # ---------------------------------------------------------
    # Validation panel — threshold tuning happens here
    # ---------------------------------------------------------
    st.subheader("Validation Metrics")
    st.caption("Tune hyperparameters and the decision threshold by watching validation-set performance live; this panel never touches the test set.")

    val_roc_auc = roc_auc_score(y_val, y_val_probs)
    val_pr_auc = average_precision_score(y_val, y_val_probs)

    m1, m2, m3 = st.columns(3)
    m1.metric("ROC-AUC (Val)", f"{val_roc_auc:.4f}")
    m2.metric("PR-AUC (Val)", f"{val_pr_auc:.4f}")
    m3.metric("Selected Threshold", f"{decision_threshold:.2f}")

    col_metric1, col_metric2 = st.columns(2)
    with col_metric1:
        st.subheader("Confusion Matrix (Val)")
        cm_val = confusion_matrix(y_val, y_val_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm_val, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["Pred No", "Pred Yes"], yticklabels=["Actual No", "Actual Yes"], ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    with col_metric2:
        st.subheader("Classification Report (Val)")
        report_val = classification_report(y_val, y_val_pred, output_dict=True)
        st.dataframe(pd.DataFrame(report_val).transpose().round(3), width='stretch')

    # ---------------------------------------------------------
    # One-shot test evaluation — run exactly once per parameter set
    # ---------------------------------------------------------
    st.markdown("---")
    st.subheader("Final Test Evaluation")
    st.caption("Click the button to run a **one-shot** final evaluation on the test set, yielding metrics untouched by the tuning process.")

    if st.button("Run Final Test Evaluation", type="primary"):
        with st.spinner("Evaluating on the test set once..."):
            y_test_probs = opt_model.predict_proba(X_test)[:, 1]
            y_test_pred = (y_test_probs >= decision_threshold).astype(int)
            st.session_state["test_eval"] = {
                "params": dict(current_params),
                "roc_auc": roc_auc_score(y_test, y_test_probs),
                "pr_auc": average_precision_score(y_test, y_test_probs),
                "accuracy": float((y_test == y_test_pred).mean()),
                "cm": confusion_matrix(y_test, y_test_pred),
                "report": classification_report(y_test, y_test_pred, output_dict=True),
            }

    test_eval = st.session_state.get("test_eval")
    if test_eval is not None:
        if test_eval["params"] != current_params:
            st.warning("⚠️ Current parameters differ from the snapshot; results below come from the previous parameter set. Please re-evaluate.")

        params = test_eval["params"]
        st.caption(
            f"Snapshot: threshold={params['threshold']:.2f} · n_estimators={params['n_estimators']} · "
            f"lr={params['learning_rate']} · depth={params['max_depth']} · leaves={params['num_leaves']} · "
            f"class_weight={params['class_weight']}"
        )

        t1, t2, t3 = st.columns(3)
        t1.metric("ROC-AUC (Test)", f"{test_eval['roc_auc']:.4f}")
        t2.metric("PR-AUC (Test)", f"{test_eval['pr_auc']:.4f}")
        t3.metric("Accuracy (Test)", f"{test_eval['accuracy']:.4f}")

        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.subheader("Confusion Matrix (Test)")
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(test_eval["cm"], annot=True, fmt="d", cmap="Blues", cbar=False,
                        xticklabels=["Pred No", "Pred Yes"], yticklabels=["Actual No", "Actual Yes"], ax=ax)
            st.pyplot(fig)
            plt.close(fig)

        with col_t2:
            st.subheader("Classification Report (Test)")
            st.dataframe(pd.DataFrame(test_eval["report"]).transpose().round(3), width='stretch')
    else:
        st.info("No test-set evaluation yet. Click the button above to get one-shot final metrics.")
