"""
Model loader utility for Streamlit dashboard.
Provides cached singleton access to the finalized production pipeline artifact.
"""

from pathlib import Path
from typing import Any

import joblib
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FINAL_MODEL_PATH = PROJECT_ROOT / "models" / "final_model" / "final_pipeline.pkl"
CANDIDATE_MODEL_PATH = PROJECT_ROOT / "models" / "candidate_model.pkl"


@st.cache_resource
def load_production_pipeline() -> tuple[Any, dict[str, Any]]:
    """
    Load the serialized final production model pipeline.
    Prioritizes models/final_model/final_pipeline.pkl.
    Falls back to models/candidate_model.pkl if final_pipeline is not available.
    """
    target_path = (
        FINAL_MODEL_PATH if FINAL_MODEL_PATH.exists() else CANDIDATE_MODEL_PATH
    )
    if not target_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {FINAL_MODEL_PATH} or {CANDIDATE_MODEL_PATH}"
        )

    payload = joblib.load(target_path)
    if isinstance(payload, dict) and "pipeline" in payload:
        return payload["pipeline"], payload.get("metadata", {})
    return payload, {}
