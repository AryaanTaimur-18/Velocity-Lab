"""
Prediction engine for Streamlit dashboard.
Formats input pre-race feature matrices, interfaces with the production pipeline,
and generates continuous and rounded finishing position predictions.
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.feature_selection import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
)


def get_required_feature_columns() -> list[str]:
    """Return the frozen list of required input feature columns for model inference."""
    features = SELECTED_NUMERICAL_FEATURES + SELECTED_CATEGORICAL_FEATURES
    return list(dict.fromkeys(features + ["Season"]))


def generate_event_predictions(
    pipeline: Pipeline,
    df_event_prerace: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate finishing position predictions for all drivers in a selected Grand Prix event.
    Enforces strict pre-race isolation: only pre-race columns and historical shift-1 features are consumed.
    """
    df_input = df_event_prerace.copy()
    req_cols = get_required_feature_columns()

    # Ensure all required features are present
    missing_cols = [c for c in req_cols if c not in df_input.columns]
    if missing_cols:
        raise ValueError(f"Missing required pre-race feature columns: {missing_cols}")

    X_pred = df_input[req_cols].reset_index(drop=True)

    # Generate continuous predictions
    raw_preds = pipeline.predict(X_pred)
    clipped_preds = np.clip(raw_preds, 1.0, 20.0)
    rounded_preds = np.round(clipped_preds).astype(int)

    # Format result presentation DataFrame
    results = pd.DataFrame(
        {
            "Driver": df_input.get("FullName", df_input.get("DriverId", "Unknown")),
            "Abbreviation": df_input.get("Abbreviation", ""),
            "Constructor": df_input.get(
                "CanonicalTeam", df_input.get("TeamName", "Unknown")
            ),
            "GridPosition": df_input.get("GridPosition", np.nan),
            "QualifyingPosition": df_input.get("QualifyingPosition", np.nan),
            "RawPrediction": np.round(raw_preds, 2),
            "PredictedPosition": np.round(clipped_preds, 2),
            "RoundedPosition": rounded_preds,
        }
    )

    # Attach actual outcome if available (for historical events)
    if "FinalPosition" in df_input.columns:
        results["ActualPosition"] = df_input["FinalPosition"].values
        results["Status"] = df_input.get("Status", "Classified").values
        results["AbsoluteError"] = np.round(
            np.abs(results["ActualPosition"] - results["PredictedPosition"]), 2
        )

    return results.sort_values(by="PredictedPosition").reset_index(drop=True)
