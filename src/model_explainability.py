"""
F1 Racing Analytics & Prediction System - Model Explainability Module
Provides global feature importance (permutation importance, normalized linear weights),
SHAP values computation, and local prediction decomposition.
"""

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline


def compute_permutation_feature_importance(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Compute permutation feature importance on out-of-sample data.
    Measures the increase in MAE when each feature is randomly shuffled.
    """
    result = permutation_importance(
        estimator=pipeline,
        X=X,
        y=y,
        scoring="neg_mean_absolute_error",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )

    df_importance = (
        pd.DataFrame(
            {
                "Feature": X.columns,
                "Importance_Mean": -result.importances_mean,  # Invert negative MAE so higher = more critical
                "Importance_Std": result.importances_std,
            }
        )
        .sort_values(by="Importance_Mean", ascending=False)
        .reset_index(drop=True)
    )

    return df_importance


def extract_linear_coefficients(
    pipeline: Pipeline,
    feature_names: list[str],
) -> pd.DataFrame:
    """
    Extract and map feature coefficients from a fitted linear/Ridge pipeline.
    Identifies directional influence (positive = increases finishing position/worse finish;
    negative = decreases finishing position/better finish).
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]

    # Get transformed feature names from ColumnTransformer
    transformed_names = preprocessor.get_feature_names_out()
    coefs = regressor.coef_

    df_coef = (
        pd.DataFrame(
            {
                "Transformed_Feature": transformed_names,
                "Coefficient": coefs,
                "Abs_Coefficient": np.abs(coefs),
                "Direction": np.where(
                    coefs > 0, "Worse Finish (+Pos)", "Better Finish (-Pos)"
                ),
            }
        )
        .sort_values(by="Abs_Coefficient", ascending=False)
        .reset_index(drop=True)
    )

    return df_coef


def compute_shap_linear_values(
    pipeline: Pipeline,
    X_train_sample: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[shap.Explanation, np.ndarray, list[str]]:
    """
    Compute exact SHAP values for linear/Ridge pipeline using LinearExplainer.
    Transforms raw features through pipeline preprocessor first.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]

    X_train_trans = preprocessor.transform(X_train_sample)
    X_test_trans = preprocessor.transform(X_test)

    feature_names = list(preprocessor.get_feature_names_out())

    # Ridge with StandardScaler gives exact linear SHAP
    explainer = shap.LinearExplainer(
        regressor,
        X_train_trans,
        feature_perturbation="interventional",
    )
    shap_values = explainer(X_test_trans)
    shap_values.feature_names = feature_names

    return shap_values, X_test_trans, feature_names


def explain_single_prediction(
    row: pd.Series,
    actual_pos: float,
    pred_pos: float,
    shap_explanation: shap.Explanation,
    top_n: int = 5,
) -> dict[str, Any]:
    """Extract local top contributing features for an individual driver-race prediction."""
    shap_row = shap_explanation.values
    feature_names = shap_explanation.feature_names

    df_local = (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "SHAP_Impact": shap_row,
                "Abs_Impact": np.abs(shap_row),
            }
        )
        .sort_values(by="Abs_Impact", ascending=False)
        .head(top_n)
    )

    return {
        "Driver": row.get("FullName", row.get("DriverId")),
        "Event": row.get("EventName"),
        "Grid": row.get("GridPosition"),
        "Actual": actual_pos,
        "Predicted": pred_pos,
        "Error": round(abs(actual_pos - pred_pos), 4),
        "Top_Drivers_Of_Prediction": df_local.to_dict(orient="records"),
    }
