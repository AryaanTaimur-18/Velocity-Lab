"""
Unit tests for Phase 7 model explainability, permutation importance, and SHAP tools.
"""

import numpy as np
import pandas as pd
import pytest

from src.feature_selection import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
)
from src.model_explainability import (
    compute_permutation_feature_importance,
    compute_shap_linear_values,
    extract_linear_coefficients,
)
from src.model_training import get_model_pipeline


@pytest.fixture
def mock_explainability_data():
    """Create minimal synthetic dataset for testing explainability functions."""
    np.random.seed(42)
    rows = []
    SELECTED_NUMERICAL_FEATURES + SELECTED_CATEGORICAL_FEATURES
    for i in range(100):
        row = {f: float(np.random.uniform(1, 20)) for f in SELECTED_NUMERICAL_FEATURES}
        row["CanonicalTeam"] = f"team_{i % 5}"
        row["TeamId"] = f"team_{i % 5}"
        row["DriverId"] = f"driver_{i % 20}"
        row["EventName"] = f"gp_{i % 10}"
        row["Season"] = 2024
        row["FinalPosition"] = row["GridPosition"] + np.random.normal(0, 1)
        row["IsTargetAvailable"] = True
        rows.append(row)
    return pd.DataFrame(rows)


def test_extract_linear_coefficients(mock_explainability_data):
    """Verify coefficient extraction from fitted Ridge pipeline."""
    pipe = get_model_pipeline("Ridge", model_params={"alpha": 10.0})
    features_with_meta = (
        SELECTED_NUMERICAL_FEATURES + SELECTED_CATEGORICAL_FEATURES + ["Season"]
    )
    X = mock_explainability_data[features_with_meta]
    y = mock_explainability_data["FinalPosition"]

    pipe.fit(X, y)
    df_coef = extract_linear_coefficients(pipe, features_with_meta)

    assert isinstance(df_coef, pd.DataFrame)
    assert "Transformed_Feature" in df_coef.columns
    assert "Coefficient" in df_coef.columns
    assert "Abs_Coefficient" in df_coef.columns
    assert len(df_coef) > 0


def test_permutation_importance(mock_explainability_data):
    """Verify permutation feature importance execution."""
    pipe = get_model_pipeline("Ridge", model_params={"alpha": 10.0})
    features_with_meta = (
        SELECTED_NUMERICAL_FEATURES + SELECTED_CATEGORICAL_FEATURES + ["Season"]
    )
    X = mock_explainability_data[features_with_meta]
    y = mock_explainability_data["FinalPosition"]

    pipe.fit(X, y)
    df_imp = compute_permutation_feature_importance(
        pipe, X.head(30), y.head(30), n_repeats=2
    )

    assert isinstance(df_imp, pd.DataFrame)
    assert "Feature" in df_imp.columns
    assert "Importance_Mean" in df_imp.columns
    assert len(df_imp) == len(X.columns)


def test_shap_linear_values(mock_explainability_data):
    """Verify linear SHAP calculation on pipeline."""
    pipe = get_model_pipeline("Ridge", model_params={"alpha": 10.0})
    features_with_meta = (
        SELECTED_NUMERICAL_FEATURES + SELECTED_CATEGORICAL_FEATURES + ["Season"]
    )
    X = mock_explainability_data[features_with_meta]
    y = mock_explainability_data["FinalPosition"]

    pipe.fit(X, y)
    shap_vals, _X_trans, feat_names = compute_shap_linear_values(
        pipe, X.head(20), X.tail(10)
    )

    assert shap_vals is not None
    assert shap_vals.values.shape[0] == 10
    assert len(feat_names) == shap_vals.values.shape[1]
