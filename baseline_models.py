import time
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
    confusion_matrix, precision_score, recall_score, f1_score
)
import lightgbm as lgb
from utils import get_processed_data, get_feature_engineered_artifacts, get_pipeline_ratios


def render_baseline_models(df: pd.DataFrame, fe_artifacts: dict = None):
    st.header("5. Baseline Model Benchmarking")
    st.markdown(
        """
        Evaluating multiple classifier families on the **fully preprocessed and engineered dataset**
        passed directly from **Stage 4 (Feature Engineering)**.

        Models support `class_weight="balanced"` to counteract the ~22% positive rate.
        """
    )

    # Fetch processed data from Stage 4 Feature Engineering
    with st.spinner("Loading feature-engineered datasets..."):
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

    st.info(
        f"📥 **Data Source:** Using model-ready matrices from **Step 4 (Feature Engineering)** "
        f"— Training: `{X_train.shape[0]:,}` samples, Testing: `{X_test.shape[0]:,}` samples "
        f"across `{X_train.shape[1]}` features."
    )

    # Expanded Model Registry
    all_available_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=100, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
        "LightGBM": lgb.LGBMClassifier(n_estimators=100, class_weight="balanced", random_state=42, verbose=-1),
        "Gaussian Naive Bayes": GaussianNB(),
    }

    selected_model_names = st.multiselect(
        "Select Baseline Models to Evaluate:",
        options=list(all_available_models.keys()),
        default=["Logistic Regression", "Decision Tree", "Random Forest", "HistGradientBoosting", "LightGBM"],
        help="Choose the classifiers to include in the horizontal performance benchmark."
    )

    if not selected_model_names:
        st.warning("⚠️ Please select at least one model to evaluate.")
        return

    models = {name: all_available_models[name] for name in selected_model_names}

    results = []
    roc_curves = {}
    pr_curves = {}
    confusion_matrices = {}

    with st.spinner("Training baseline classifiers..."):
        for name, model in models.items():
            t0 = time.time()
            model.fit(X_train, y_train)
            train_time = time.time() - t0

            y_prob = model.predict_proba(X_test)[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)

            roc_auc = roc_auc_score(y_test, y_prob)
            pr_auc = average_precision_score(y_test, y_prob)
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            prec, rec, _ = precision_recall_curve(y_test, y_prob)

            roc_curves[name] = (fpr, tpr, roc_auc)
            pr_curves[name] = (rec, prec, pr_auc)
            confusion_matrices[name] = confusion_matrix(y_test, y_pred)

            results.append({
                "Model": name,
                "ROC-AUC": f"{roc_auc:.4f}",
                "PR-AUC": f"{pr_auc:.4f}",
                "Precision": f"{precision_score(y_test, y_pred):.4f}",
                "Recall": f"{recall_score(y_test, y_pred):.4f}",
                "F1": f"{f1_score(y_test, y_pred):.4f}",
                "Accuracy": f"{(y_test == y_pred).mean():.4f}",
                "Train Time": f"{train_time:.2f}s"
            })

    col1, col2 = st.columns([1, 1.2])
    with col1:
        st.subheader("Performance Metrics")
        st.caption("Precision / Recall / F1 are computed on the positive class (RainTomorrow = Yes) at the default decision threshold 0.5.")
        st.dataframe(pd.DataFrame(results), width='stretch', hide_index=True)

    with col2:
        curve_tab1, curve_tab2 = st.tabs(["ROC Curves", "PR Curves (Precision-Recall)"])
        with curve_tab1:
            fig, ax = plt.subplots(figsize=(6, 3.8))
            for name, (fpr, tpr, auc_val) in roc_curves.items():
                ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.6)
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title("Test Set ROC Curves")
            ax.legend(fontsize=8, loc="lower right")
            st.pyplot(fig)
            plt.close(fig)

        with curve_tab2:
            fig_pr, ax_pr = plt.subplots(figsize=(6, 3.8))
            baseline_pr = (y_test == 1).mean()
            for name, (rec, prec, pr_val) in pr_curves.items():
                ax_pr.plot(rec, prec, label=f"{name} (AP = {pr_val:.3f})")
            ax_pr.axhline(baseline_pr, color="k", linestyle="--", alpha=0.6, label=f"No Skill ({baseline_pr:.2f})")
            ax_pr.set_xlabel("Recall")
            ax_pr.set_ylabel("Precision")
            ax_pr.set_title("Test Set Precision-Recall Curves")
            ax_pr.legend(fontsize=8, loc="lower left")
            st.pyplot(fig_pr)
            plt.close(fig_pr)

    # ---------------------------------------------------------
    # Metrics Interpretation & Priority Analysis Guide
    # ---------------------------------------------------------
    st.markdown("---")
    with st.expander("📘 Metrics Deep-Dive: Which Metric Matters Most? (Click to expand)", expanded=True):
        st.markdown(
            """
            ### 🎯 Bottom Line: Which Metric Should You Focus On?

            For Australian rain prediction (binary classification, ~**22%** positive rate / class imbalance), the priority order of metrics is:

            1. 🥇 **Primary discriminative metric: PR-AUC (Precision-Recall AUC / Average Precision, AP)** ⭐⭐⭐⭐⭐
               - **Why not ROC-AUC?** About **78% of samples are non-rain negatives**. ROC-AUC's x-axis is the false positive rate $FPR = \\frac{FP}{TN + FP}$, whose denominator includes the huge $TN$ base, so even many false alarms ($FP$) keep $FPR$ looking small — **ROC-AUC tends to be inflated and insensitive to false alarms**.
               - **PR-AUC focuses only on the rain positive class**, directly measuring the Precision-Recall trade-off. Under class imbalance, **PR-AUC is the most reliable indicator of a model's true forecasting power** (e.g., LightGBM `0.735` clearly beats Decision Tree `0.650`).

            2. 🥈 **Primary business metric: Recall and F1-Score** ⭐⭐⭐⭐
               - **Missed rain is the costliest failure**: in weather warnings and daily planning, **"missing rain" (False Negative) usually hurts far more than "false rain alerts" (False Positive)**. Missing rain means no umbrella, late flood precautions, etc. Business therefore demands high **Recall** (with `class_weight='balanced'`, current models reach 74%-79% Recall).
               - **F1-Score** is the harmonic mean of Precision and Recall — balancing "catch rain" against "avoid crying wolf every day".

            3. ⚠️ **Most deceptive metric: Accuracy** ⭐
               - A trivial baseline that always predicts **"no rain"** already reaches **78%** Accuracy, yet its Recall is 0 and it is useless. Under imbalance, **never judge by Accuracy alone**.

            4. 🥉 **Coarse screening baseline: ROC-AUC** ⭐⭐⭐
               - Measures overall ranking ability across all possible thresholds (random guess = 0.5). Useful for early-stage model family screening.

            ---

            ### 📊 Metric Quick Reference Table

            | Metric | Formula / Definition | Business Meaning in Weather Forecasting | Priority Here |
            |---|---|---|:---:|
            | **PR-AUC** | Area under the Precision-Recall curve | Overall quality of positive-class (rain) predictions across all thresholds | **High (⭐⭐⭐⭐⭐)** |
            | **Recall** | $\\frac{TP}{TP + FN}$ | **Share of actual rain days correctly predicted** (miss-prevention) | **High (⭐⭐⭐⭐)** |
            | **F1-Score** | $2 \\times \\frac{\\text{Precision} \\times \\text{Recall}}{\\text{Precision} + \\text{Recall}}$ | Harmonic mean balancing miss-prevention and false-alarm avoidance | **High (⭐⭐⭐⭐)** |
            | **ROC-AUC** | Area under the ROC curve (TPR vs FPR) | Threshold-independent global ranking power | **Medium (⭐⭐⭐)** |
            | **Precision** | $\\frac{TP}{TP + FP}$ | **Share of predicted-rain days that truly rained** (false-alarm avoidance) | **Medium (⭐⭐⭐)** |
            | **Train Time** | Fit duration (seconds) | Trade-off between compute budget and training speed in deployment | **Reference (⭐⭐)** |
            | **Accuracy** | $\\frac{TP + TN}{Total}$ | Overall correctness, easily inflated by the 78% non-rain majority | **Low (⭐)** |

            > 💡 **Tip**: The Precision, Recall, and F1 values in the baseline table are computed at the default threshold `0.5`. To tune toward "catch more rain" or "fewer false alarms", go to **Stage 6 (Model Optimization)** and adjust the decision-threshold slider.
            """
        )

    st.subheader("Confusion Matrices (Threshold = 0.5)")
    cols_per_row = 3
    model_names = list(models.keys())
    for i in range(0, len(model_names), cols_per_row):
        row_models = model_names[i:i + cols_per_row]
        cm_cols = st.columns(len(row_models))
        for col, name in zip(cm_cols, row_models):
            with col:
                fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
                sns.heatmap(
                    confusion_matrices[name],
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    cbar=False,
                    xticklabels=["Pred No", "Pred Yes"],
                    yticklabels=["Actual No", "Actual Yes"],
                    ax=ax_cm
                )
                ax_cm.set_title(name, fontsize=11)
                st.pyplot(fig_cm)
                plt.close(fig_cm)

