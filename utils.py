import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

@st.cache_data
def load_data(file_path: str = "weatherAUS.csv"):
    """
    Load the Australian weather dataset.
    Returns (DataFrame, None) on success or (None, error_message) on failure.
    """
    try:
        df = pd.read_csv(file_path)
        df["Date"] = pd.to_datetime(df["Date"])
        return df, None
    except FileNotFoundError:
        return None, f"File '{file_path}' was not found in the project root directory."
    except Exception as e:
        return None, f"An unexpected error occurred while reading the file: {str(e)}"


@st.dialog("Dataset Loading Status")
def show_data_status_popup(df: pd.DataFrame = None, error_msg: str = None):
    """Modal popup displaying load status and metadata or error diagnostics."""
    if error_msg:
        st.error(f"❌ Failed to Load Dataset: {error_msg}")
        st.warning("Please place 'weatherAUS.csv' in the project root folder and reload.")
    else:
        st.success("✅ Dataset Loaded Successfully!")
        st.write(f"- **Total Records:** {df.shape[0]:,}")
        st.write(f"- **Total Features:** {df.shape[1]}")
        st.write(f"- **Date Range:** {df['Date'].dt.date.min()} to {df['Date'].dt.date.max()}")

    if st.button("Close", width='stretch', type="primary"):
        st.rerun()


@st.cache_data
def get_processed_data(df: pd.DataFrame, train_ratio: float = 0.8):
    """
    Executes end-to-end Feature Engineering and Preprocessing strictly on the train split
    to prevent temporal data leakage.

    Returns:
        X_train (pd.DataFrame), X_test (pd.DataFrame),
        y_train (pd.Series), y_test (pd.Series),
        feature_names (list)
    """
    # 1. Clean Target & Sort Chronologically
    clean_df = df.dropna(subset=["RainTomorrow"]).copy()
    clean_df["RainTomorrow"] = (clean_df["RainTomorrow"] == "Yes").astype(int)
    clean_df = clean_df.sort_values("Date").reset_index(drop=True)

    # 2. Feature Engineering (Domain & Cyclical Features)
    clean_df["Month"] = clean_df["Date"].dt.month
    clean_df["Month_Sin"] = np.sin(2 * np.pi * clean_df["Month"] / 12)
    clean_df["Month_Cos"] = np.cos(2 * np.pi * clean_df["Month"] / 12)
    clean_df["Temp_Range"] = clean_df["MaxTemp"] - clean_df["MinTemp"]
    clean_df["Humidity_Diff"] = clean_df["Humidity9am"] - clean_df["Humidity3pm"]
    clean_df["Pressure_Diff"] = clean_df["Pressure3pm"] - clean_df["Pressure9am"]

    # 3. Chronological Train-Test Split (80/20)
    split_idx = int(len(clean_df) * train_ratio)
    train_df = clean_df.iloc[:split_idx].copy()
    test_df = clean_df.iloc[split_idx:].copy()

    y_train = train_df["RainTomorrow"].reset_index(drop=True)
    y_test = test_df["RainTomorrow"].reset_index(drop=True)

    # Separate feature sets
    drop_cols = ["Date", "RainTomorrow", "Month"]
    X_train_raw = train_df.drop(columns=drop_cols)
    X_test_raw = test_df.drop(columns=drop_cols)

    num_cols = X_train_raw.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train_raw.select_dtypes(include=["object"]).columns.tolist()

    # 4. Imputation (Fit on Train, Transform Both)
    num_medians = X_train_raw[num_cols].median()
    cat_modes = X_train_raw[cat_cols].mode().iloc[0]

    X_train_imp = X_train_raw.copy()
    X_test_imp = X_test_raw.copy()

    X_train_imp[num_cols] = X_train_imp[num_cols].fillna(num_medians)
    X_test_imp[num_cols] = X_test_imp[num_cols].fillna(num_medians)

    X_train_imp[cat_cols] = X_train_imp[cat_cols].fillna(cat_modes)
    X_test_imp[cat_cols] = X_test_imp[cat_cols].fillna(cat_modes)

    # 5. Outlier Capping via IQR (Fit bounds on Train)
    X_train_cap = X_train_imp.copy()
    X_test_cap = X_test_imp.copy()

    for col in num_cols:
        q1 = X_train_imp[col].quantile(0.25)
        q3 = X_train_imp[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        X_train_cap[col] = np.clip(X_train_imp[col], lower_bound, upper_bound)
        X_test_cap[col] = np.clip(X_test_imp[col], lower_bound, upper_bound)

    # 6. Categorical Encoding (Binary Map + One-Hot Encoding)
    if "RainToday" in X_train_cap.columns:
        X_train_cap["RainToday"] = (X_train_cap["RainToday"] == "Yes").astype(int)
        X_test_cap["RainToday"] = (X_test_cap["RainToday"] == "Yes").astype(int)
        ohe_cols = [c for c in cat_cols if c != "RainToday"]
    else:
        ohe_cols = cat_cols

    X_train_enc = pd.get_dummies(X_train_cap, columns=ohe_cols, drop_first=True)
    X_test_enc = pd.get_dummies(X_test_cap, columns=ohe_cols, drop_first=True)
    X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0)

    # 7. Numerical Scaling (StandardScaler fit on Train)
    scaler = StandardScaler()
    X_train_scaled = X_train_enc.copy()
    X_test_scaled = X_test_enc.copy()

    X_train_scaled[num_cols] = scaler.fit_transform(X_train_enc[num_cols])
    X_test_scaled[num_cols] = scaler.transform(X_test_enc[num_cols])

    return X_train_scaled, X_test_scaled, y_train, y_test, list(X_train_scaled.columns)