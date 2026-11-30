"""
Data loader utility for Streamlit dashboard.
Provides cached loading for historical datasets, predictions, and report metrics.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"


@st.cache_data
def load_historical_data() -> pd.DataFrame:
    """Load cleaned historical F1 race dataset (2018–2025)."""
    file_path = DATA_DIR / "interim" / "cleaned_f1_data.csv"
    if not file_path.exists():
        # Fallback to processed train+val+test
        train_path = DATA_DIR / "processed" / "train_features.csv"
        val_path = DATA_DIR / "processed" / "val_features.csv"
        test_path = DATA_DIR / "processed" / "test_features.csv"
        dfs = [pd.read_csv(p) for p in [train_path, val_path, test_path] if p.exists()]
        df = pd.concat(dfs, ignore_index=True)
    else:
        df = pd.read_csv(file_path)
    return df


@st.cache_data
def load_engineered_features() -> pd.DataFrame:
    """Load master engineered features dataset with pre-race attributes."""
    file_path = DATA_DIR / "processed" / "engineered_features.csv"
    if not file_path.exists():
        train_path = DATA_DIR / "processed" / "train_features.csv"
        val_path = DATA_DIR / "processed" / "val_features.csv"
        test_path = DATA_DIR / "processed" / "test_features.csv"
        dfs = [pd.read_csv(p) for p in [train_path, val_path, test_path] if p.exists()]
        return pd.concat(dfs, ignore_index=True)
    return pd.read_csv(file_path)


@st.cache_data
def load_final_test_predictions() -> pd.DataFrame:
    """Load granular 2025 final test set predictions with actuals and residuals."""
    file_path = REPORTS_DIR / "final_test_predictions.csv"
    if file_path.exists():
        return pd.read_csv(file_path)
    return pd.DataFrame()


@st.cache_data
def load_final_test_metrics() -> pd.DataFrame:
    """Load benchmark comparison table of final test evaluation metrics."""
    file_path = REPORTS_DIR / "final_test_metrics.csv"
    if file_path.exists():
        return pd.read_csv(file_path)
    return pd.DataFrame()


@st.cache_data
def load_explainability_data() -> dict[str, pd.DataFrame]:
    """Load permutation importance and standardized model weights."""
    perm_path = REPORTS_DIR / "test_permutation_importance.csv"
    coef_path = REPORTS_DIR / "final_model_coefficients.csv"

    df_perm = pd.read_csv(perm_path) if perm_path.exists() else pd.DataFrame()
    df_coef = pd.read_csv(coef_path) if coef_path.exists() else pd.DataFrame()

    return {
        "permutation": df_perm,
        "coefficients": df_coef,
    }


@st.cache_data
def load_case_studies() -> dict[str, Any]:
    """Load representative individual prediction case studies."""
    case_path = REPORTS_DIR / "case_studies.json"
    if case_path.exists():
        with open(case_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data
def load_model_card_text() -> str:
    """Load raw markdown text of the official Model Card."""
    card_path = REPORTS_DIR / "model_card.md"
    if card_path.exists():
        with open(card_path, "r", encoding="utf-8") as f:
            return f.read()
    return "Model Card not found."
