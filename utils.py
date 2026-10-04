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


def get_pipeline_ratios():
    """
    Single source of truth for the chronological split ratios.

    Stage 3's slider writes `st.session_state['prep_split_slider']`; the modeling
    stages (5-7) read it here, so every page shares one split configuration.
    Validation is fixed at 15% of all records; the remainder is the test set.
    """
    return st.session_state.get("prep_split_slider", 0.7), 0.15


def preprocess_data(df: pd.DataFrame, train_ratio: float = 0.7, val_ratio: float = 0.15):
    """
    Stage 3: Data Preprocessing
    Cleans target, sorts chronologically, splits into Train / Val / Test,
    imputes missing values (fit on train), and caps outliers via IQR (fit on train).
    Returns prep_artifacts dict containing clean datasets in original physical units.
    """
    # 1. Clean target & sort chronologically
    clean_df = df.dropna(subset=["RainTomorrow"]).copy()
    clean_df["RainTomorrow"] = (clean_df["RainTomorrow"] == "Yes").astype(int)
    clean_df = clean_df.sort_values("Date").reset_index(drop=True)

    # 2. Chronological train / validation / test split
    total = len(clean_df)
    eff_val_ratio = min(val_ratio, (1 - train_ratio) / 2)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * eff_val_ratio)

    train_df = clean_df.iloc[:train_end].copy()
    val_df = clean_df.iloc[train_end:val_end].copy()
    test_df = clean_df.iloc[val_end:].copy()

    y_train = train_df["RainTomorrow"].reset_index(drop=True)
    y_val = val_df["RainTomorrow"].reset_index(drop=True) if len(val_df) else None
    y_test = test_df["RainTomorrow"].reset_index(drop=True)

    # Retain Date for subsequent feature engineering, drop target
    X_train_raw = train_df.drop(columns=["RainTomorrow"])
    X_val_raw = val_df.drop(columns=["RainTomorrow"]) if len(val_df) else None
    X_test_raw = test_df.drop(columns=["RainTomorrow"])

    feature_cols = [c for c in X_train_raw.columns if c != "Date"]
    num_cols = X_train_raw[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train_raw[feature_cols].select_dtypes(include=["object"]).columns.tolist()

    # 3. Imputation — fit on train only
    num_medians = X_train_raw[num_cols].median()
    cat_modes = X_train_raw[cat_cols].mode().iloc[0]

    def _impute(raw):
        if raw is None:
            return None
        out = raw.copy()
        out[num_cols] = out[num_cols].fillna(num_medians)
        out[cat_cols] = out[cat_cols].fillna(cat_modes)
        return out

    X_train_imp = _impute(X_train_raw)
    X_val_imp = _impute(X_val_raw)
    X_test_imp = _impute(X_test_raw)

    # 4. Outlier capping via IQR — bounds fit on train only
    cap_bounds = {}
    for col in num_cols:
        q1 = X_train_imp[col].quantile(0.25)
        q3 = X_train_imp[col].quantile(0.75)
        iqr = q3 - q1
        cap_bounds[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    def _cap(imp):
        if imp is None:
            return None
        out = imp.copy()
        for col, (lo, hi) in cap_bounds.items():
            out[col] = np.clip(out[col], lo, hi)
        return out

    X_train_cap = _cap(X_train_imp)
    X_val_cap = _cap(X_val_imp)
    X_test_cap = _cap(X_test_imp)

    split_info = {
        "total": total,
        "train_ratio": train_ratio,
        "val_ratio": eff_val_ratio,
        "test_ratio": round(1 - train_ratio - eff_val_ratio, 4),
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "train_period": (train_df["Date"].dt.date.min(), train_df["Date"].dt.date.max()),
        "val_period": (val_df["Date"].dt.date.min(), val_df["Date"].dt.date.max()) if len(val_df) else (None, None),
        "test_period": (test_df["Date"].dt.date.min(), test_df["Date"].dt.date.max()),
    }

    return {
        "train_df": X_train_cap,
        "val_df": X_val_cap,
        "test_df": X_test_cap,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "num_medians": num_medians,
        "cat_modes": cat_modes,
        "cap_bounds": cap_bounds,
        "split_info": split_info,
        "train_raw": X_train_raw.drop(columns=["Date"]),
        "train_imputed": X_train_imp.drop(columns=["Date"]),
        "train_capped": X_train_cap.drop(columns=["Date"]),
    }


def engineer_features(prep: dict):
    """
    Stage 4: Feature Engineering
    Takes preprocessed (cleaned, imputed, capped) datasets from Stage 3,
    derives cyclical temporal and meteorological differential features,
    applies categorical encoding (binary mapping & One-Hot), and standardizes
    numerical features (StandardScaler fit on train only).
    Returns fe_artifacts containing model-ready splits and feature metadata.
    """
    train_df = prep["train_df"].copy()
    val_df = prep["val_df"].copy() if prep["val_df"] is not None else None
    test_df = prep["test_df"].copy()

    def _derive_features(df_split):
        if df_split is None:
            return None
        out = df_split.copy()
        out["Month"] = out["Date"].dt.month
        out["Month_Sin"] = np.sin(2 * np.pi * out["Month"] / 12)
        out["Month_Cos"] = np.cos(2 * np.pi * out["Month"] / 12)
        out["Temp_Range"] = out["MaxTemp"] - out["MinTemp"]
        out["Humidity_Diff"] = out["Humidity9am"] - out["Humidity3pm"]
        out["Pressure_Diff"] = out["Pressure3pm"] - out["Pressure9am"]
        return out.drop(columns=["Date", "Month"])

    X_train_fe = _derive_features(train_df)
    X_val_fe = _derive_features(val_df)
    X_test_fe = _derive_features(test_df)

    engineered_features = ["Month_Sin", "Month_Cos", "Temp_Range", "Humidity_Diff", "Pressure_Diff"]
    all_num_cols = prep["num_cols"] + engineered_features
    cat_cols = prep["cat_cols"]

    # Categorical encoding: binary mapping + one-hot (drop_first)
    def _binarize(df_split):
        if df_split is None:
            return None
        out = df_split.copy()
        if "RainToday" in out.columns:
            out["RainToday"] = (out["RainToday"] == "Yes").astype(int)
        return out

    X_train_bin = _binarize(X_train_fe)
    X_val_bin = _binarize(X_val_fe)
    X_test_bin = _binarize(X_test_fe)

    ohe_cols = [c for c in cat_cols if c != "RainToday"]

    X_train_enc = pd.get_dummies(X_train_bin, columns=ohe_cols, drop_first=True)
    X_val_enc = pd.get_dummies(X_val_bin, columns=ohe_cols, drop_first=True) if X_val_bin is not None else None
    X_test_enc = pd.get_dummies(X_test_bin, columns=ohe_cols, drop_first=True)

    # Align test/val columns with train columns to handle unseen dummy levels
    if X_val_enc is not None:
        X_val_enc = X_val_enc.reindex(columns=X_train_enc.columns, fill_value=0)
    X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0)

    # Numerical scaling — StandardScaler fit on train only
    scaler = StandardScaler()
    X_train_scaled = X_train_enc.copy()
    X_train_scaled[all_num_cols] = scaler.fit_transform(X_train_enc[all_num_cols])

    def _scale(enc):
        if enc is None:
            return None
        out = enc.copy()
        out[all_num_cols] = scaler.transform(enc[all_num_cols])
        return out

    X_val_scaled = _scale(X_val_enc)
    X_test_scaled = _scale(X_test_enc)

    return {
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "y_train": prep["y_train"],
        "y_val": prep["y_val"],
        "y_test": prep["y_test"],
        "feature_names": list(X_train_scaled.columns),
        "engineered_features": engineered_features,
        "all_num_cols": all_num_cols,
        "scaler": scaler,
        "train_fe_unscaled": X_train_fe,
        "train_encoded": X_train_enc,
        "train_scaled": X_train_scaled,
        "split_info": prep["split_info"],
    }


@st.cache_data
def get_preprocessed_artifacts(df: pd.DataFrame, train_ratio: float = 0.7, val_ratio: float = 0.15):
    """Cached accessor for Stage 3 Preprocessing output."""
    return preprocess_data(df, train_ratio=train_ratio, val_ratio=val_ratio)


@st.cache_data
def get_feature_engineered_artifacts(df: pd.DataFrame, train_ratio: float = 0.7, val_ratio: float = 0.15):
    """Cached accessor for Stage 4 Feature Engineering output (chains prep -> fe)."""
    prep = get_preprocessed_artifacts(df, train_ratio=train_ratio, val_ratio=val_ratio)
    return engineer_features(prep)


@st.cache_data
def get_pipeline_artifacts(df: pd.DataFrame, train_ratio: float = 0.7, val_ratio: float = 0.15):
    """
    Combined end-to-end pipeline artifacts ensuring 100% backward compatibility
    for existing tests and downstream modules.
    """
    prep = get_preprocessed_artifacts(df, train_ratio=train_ratio, val_ratio=val_ratio)
    fe = engineer_features(prep)
    combined = {
        **prep,
        **fe,
        "prep_artifacts": prep,
        "fe_artifacts": fe,
    }
    return combined


@st.cache_data
def get_processed_data(df: pd.DataFrame, train_ratio: float = 0.7, val_ratio: float = 0.15):
    """
    Model-ready splits for the modeling pages.

    Returns:
        X_train (pd.DataFrame), X_val (pd.DataFrame | None), X_test (pd.DataFrame),
        y_train (pd.Series), y_val (pd.Series | None), y_test (pd.Series),
        feature_names (list)
    """
    arts = get_pipeline_artifacts(df, train_ratio=train_ratio, val_ratio=val_ratio)
    return (
        arts["X_train"],
        arts["X_val"],
        arts["X_test"],
        arts["y_train"],
        arts["y_val"],
        arts["y_test"],
        arts["feature_names"],
    )

