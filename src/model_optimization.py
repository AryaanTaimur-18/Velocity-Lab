"""
F1 Racing Analytics & Prediction System - Model Optimization Module
Performs hyperparameter search via time-aware expanding-window CV,
manages model serialization, and logs experiment tracking results.
"""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV

from src.model_training import F1SeasonTimeSeriesSplit, get_model_pipeline


def get_search_spaces() -> dict[str, dict[str, Any]]:
    """Define disciplined hyperparameter distributions for candidate models."""
    return {
        "Ridge": {
            "regressor__alpha": [0.01, 0.1, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0],
            "regressor__solver": ["auto", "saga", "lsqr"],
        },
        "RandomForest": {
            "regressor__n_estimators": [100, 150, 200, 250],
            "regressor__max_depth": [4, 6, 8, 10, 12, None],
            "regressor__min_samples_leaf": [2, 4, 8, 12],
            "regressor__max_features": ["sqrt", 0.5, 0.7, 1.0],
        },
        "GradientBoosting": {
            "regressor__n_estimators": [80, 120, 160, 200],
            "regressor__learning_rate": [0.02, 0.04, 0.06, 0.1],
            "regressor__max_depth": [3, 4, 5],
            "regressor__min_samples_leaf": [2, 4, 8],
            "regressor__subsample": [0.75, 0.85, 0.95],
        },
        "HistGradientBoosting": {
            "regressor__max_iter": [80, 120, 160, 200],
            "regressor__learning_rate": [0.02, 0.04, 0.06, 0.1],
            "regressor__max_depth": [3, 4, 5, 6],
            "regressor__min_samples_leaf": [8, 12, 16, 24],
            "regressor__l2_regularization": [0.0, 0.1, 1.0, 5.0],
        },
        "LightGBM": {
            "regressor__n_estimators": [80, 120, 160, 200],
            "regressor__learning_rate": [0.02, 0.04, 0.06, 0.08],
            "regressor__max_depth": [3, 4, 5, 6],
            "regressor__num_leaves": [15, 23, 31, 45],
            "regressor__min_child_samples": [10, 20, 30],
            "regressor__subsample": [0.75, 0.85, 0.95],
            "regressor__colsample_bytree": [0.7, 0.85, 1.0],
            "regressor__reg_alpha": [0.0, 0.1, 1.0],
            "regressor__reg_lambda": [0.0, 0.1, 1.0, 5.0],
        },
        "XGBoost": {
            "regressor__n_estimators": [80, 120, 160, 200],
            "regressor__learning_rate": [0.02, 0.04, 0.06, 0.08],
            "regressor__max_depth": [3, 4, 5],
            "regressor__subsample": [0.75, 0.85, 0.95],
            "regressor__colsample_bytree": [0.7, 0.85, 1.0],
            "regressor__reg_alpha": [0.0, 0.1, 1.0],
            "regressor__reg_lambda": [1.0, 5.0, 10.0],
        },
    }


def optimize_model_hyperparameters(
    model_name: str,
    df_train: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "FinalPosition",
    n_iter: int = 25,
    random_state: int = 42,
) -> tuple[Any, dict[str, Any], float]:
    """
    Run time-aware randomized search CV for a given model family.
    Uses negative mean absolute error scoring to minimize finishing position deviation.
    """
    search_spaces = get_search_spaces()
    if model_name not in search_spaces:
        raise ValueError(f"No search space defined for {model_name}")

    param_distributions = search_spaces[model_name]
    base_pipeline = get_model_pipeline(model_name, random_state=random_state)

    cv = F1SeasonTimeSeriesSplit(season_col="Season", min_train_seasons=1)

    # Note: For CV splitting within RandomizedSearchCV, X must contain the 'Season' column
    # We pass df_train with features + Season
    cols_to_pass = list(dict.fromkeys(feature_cols + ["Season"]))
    X = df_train[cols_to_pass].reset_index(drop=True)
    y = df_train[target_col].reset_index(drop=True)

    cv_splits = list(cv.split(X, y))

    search = RandomizedSearchCV(
        estimator=base_pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="neg_mean_absolute_error",
        cv=cv_splits,
        random_state=random_state,
        n_jobs=-1,
        refit=True,
        verbose=0,
    )

    search.fit(X, y)

    best_pipeline = search.best_estimator_
    best_params = search.best_params_
    best_score = float(-search.best_score_)

    return best_pipeline, best_params, best_score


def save_candidate_model(
    pipeline: Any,
    filepath: Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Serialize the trained pipeline and its metadata to disk."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pipeline": pipeline,
        "metadata": metadata or {},
    }
    joblib.dump(payload, filepath)
    print(f"Candidate model successfully serialized to: {filepath}")


def load_candidate_model(filepath: Path) -> tuple[Any, dict[str, Any]]:
    """Load the candidate model pipeline and metadata from disk."""
    payload = joblib.load(filepath)
    if isinstance(payload, dict) and "pipeline" in payload:
        return payload["pipeline"], payload.get("metadata", {})
    return payload, {}
