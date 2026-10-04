import matplotlib.pyplot as plt
import streamlit as st
from utils import load_data, show_data_status_popup, get_pipeline_ratios, get_preprocessed_artifacts, get_feature_engineered_artifacts
from data_understanding import render_data_understanding
from eda import render_eda
from data_preprocessing import render_data_preprocessing
from feature_engineering import render_feature_engineering
from baseline_models import render_baseline_models
from model_interpretation import render_model_interpretation
from model_optimization import render_model_optimization

st.set_page_config(
    page_title="Rain in Australia ML Pipeline",
    page_icon="🌧️",
    layout="wide"
)

plt.close("all")

# Attempt to load dataset
df, error_msg = load_data()

# Trigger popup automatically on initial launch
if "popup_shown" not in st.session_state:
    st.session_state["popup_shown"] = True
    show_data_status_popup(df=df, error_msg=error_msg)

# Sidebar controls
st.sidebar.title("🌧️ Rain Prediction ML")
if st.sidebar.button("📊 View Data Status", width='stretch'):
    show_data_status_popup(df=df, error_msg=error_msg)

# Halt execution if data is missing
if df is None:
    st.error(f"❌ Pipeline halted: {error_msg}")
    st.info("💡 Please add 'weatherAUS.csv' to your project directory and refresh the page.")
    st.stop()

st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Select Stage:",
    [
        "1. Data Understanding",
        "2. EDA",
        "3. Data Preprocessing",
        "4. Feature Engineering",
        "5. Baseline Models",
        "6. Model Optimization",
        "7. Model Interpretation"
    ]
)

# Manage chained pipeline state
train_ratio, val_ratio = get_pipeline_ratios()
prep_artifacts = get_preprocessed_artifacts(df, train_ratio=train_ratio, val_ratio=val_ratio)
fe_artifacts = get_feature_engineered_artifacts(df, train_ratio=train_ratio, val_ratio=val_ratio)
st.session_state["prep_artifacts"] = prep_artifacts
st.session_state["fe_artifacts"] = fe_artifacts

# Pipeline routing with explicit dependency injection
if page == "1. Data Understanding":
    render_data_understanding(df)
elif page == "2. EDA":
    render_eda(df)
elif page == "3. Data Preprocessing":
    render_data_preprocessing(df, prep_artifacts=prep_artifacts)
elif page == "4. Feature Engineering":
    render_feature_engineering(df, prep_artifacts=prep_artifacts, fe_artifacts=fe_artifacts)
elif page == "5. Baseline Models":
    render_baseline_models(df, fe_artifacts=fe_artifacts)
elif page == "6. Model Optimization":
    render_model_optimization(df, fe_artifacts=fe_artifacts)
elif page == "7. Model Interpretation":
    render_model_interpretation(df, fe_artifacts=fe_artifacts)


