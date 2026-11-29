"""
F1 Racing Analytics & Prediction System - Model Training Module
Handles time-aware cross-validation, preprocessing pipelines, algorithm definitions,
and reproducible training workflows for Grand Prix finishing position regression.
"""

from collections.abc import Generator
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.feature_selection import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
)


class F1SeasonTimeSeriesSplit:
    """
    Time-aware expanding-window cross-validation generator.
    Respects chronological seasons and preserves race-level grouping:
      Fold 1: Train 2018        -> Val 2019
      Fold 2: Train 2018–2019   -> Val 2020
      Fold 3: Train 2018–2020   -> Val 2021
      Fold 4: Train 2018–2021   -> Val 2022
      Fold 5: Train 2018–2022   -> Val 2023
    """

    def __init__(self, season_col: str = "Season", min_train_seasons: int = 1):
        self.season_col = season_col
        self.min_train_seasons = min_train_seasons

    def split(
        self, X: pd.DataFrame, y: pd.Series | None = None, groups: Any | None = None
    ) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        seasons = sorted(X[self.season_col].unique())
        n_seasons = len(seasons)

        for i in range(self.min_train_seasons, n_seasons):
            train_seasons = seasons[:i]
            val_season = seasons[i]

            train_idx = np.where(X[self.season_col].isin(train_seasons))[0]
            val_idx = np.where(X[self.season_col] == val_season)[0]

            yield train_idx, val_idx

    def get_n_splits(
        self, X: pd.DataFrame, y: Any | None = None, groups: Any | None = None
    ) -> int:
        seasons = sorted(X[self.season_col].unique())
        return max(0, len(seasons) - self.min_train_seasons)


def build_linear_preprocessor(
    numerical_features: list[str] = SELECTED_NUMERICAL_FEATURES,
    categorical_features: list[str] = SELECTED_CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """
    Build scikit-learn ColumnTransformer for linear/regularized models.
    Applies median imputation and standard scaling to numerical features,
    and one-hot encoding (ignoring unknown categories) to categorical features.
    """
    num_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        [
            ("num", num_pipeline, numerical_features),
            ("cat", cat_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def build_tree_preprocessor(
    numerical_features: list[str] = SELECTED_NUMERICAL_FEATURES,
    categorical_features: list[str] = SELECTED_CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """
    Build scikit-learn ColumnTransformer for tree-based models.
    Applies median imputation to numerical features (no scaling required),
    and ordinal encoding to categorical features to retain native tree splits.
    """
    num_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    cat_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            ),
        ]
    )

    return ColumnTransformer(
        [
            ("num", num_pipeline, numerical_features),
            ("cat", cat_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def get_model_pipeline(
    model_name: str,
    model_params: dict[str, Any] | None = None,
    numerical_features: list[str] = SELECTED_NUMERICAL_FEATURES,
    categorical_features: list[str] = SELECTED_CATEGORICAL_FEATURES,
    random_state: int = 42,
) -> Pipeline:
    """
    Construct a complete, leak-free Scikit-learn Pipeline incorporating
    feature preprocessing and estimator.
    """
    params = model_params or {}

    if model_name == "DummyMean":
        preprocessor = build_linear_preprocessor(
            numerical_features, categorical_features
        )
        regressor = DummyRegressor(strategy="mean")

    elif model_name == "DummyMedian":
        preprocessor = build_linear_preprocessor(
            numerical_features, categorical_features
        )
        regressor = DummyRegressor(strategy="median")

    elif model_name == "LinearRegression":
        preprocessor = build_linear_preprocessor(
            numerical_features, categorical_features
        )
        regressor = LinearRegression(**params)

    elif model_name == "Ridge":
        preprocessor = build_linear_preprocessor(
            numerical_features, categorical_features
        )
        p = {"alpha": 10.0, "random_state": random_state}
        p.update(params)
        regressor = Ridge(**p)

    elif model_name == "RandomForest":
        preprocessor = build_tree_preprocessor(numerical_features, categorical_features)
        p = {
            "n_estimators": 150,
            "max_depth": 8,
            "min_samples_leaf": 4,
            "random_state": random_state,
            "n_jobs": -1,
        }
        p.update(params)
        regressor = RandomForestRegressor(**p)

    elif model_name == "ExtraTrees":
        preprocessor = build_tree_preprocessor(numerical_features, categorical_features)
        p = {
            "n_estimators": 150,
            "max_depth": 8,
            "min_samples_leaf": 4,
            "random_state": random_state,
            "n_jobs": -1,
        }
        p.update(params)
        regressor = ExtraTreesRegressor(**p)

    elif model_name == "GradientBoosting":
        preprocessor = build_tree_preprocessor(numerical_features, categorical_features)
        p = {
            "n_estimators": 120,
            "learning_rate": 0.05,
            "max_depth": 4,
            "min_samples_leaf": 4,
            "subsample": 0.85,
            "random_state": random_state,
        }
        p.update(params)
        regressor = GradientBoostingRegressor(**p)

    elif model_name == "HistGradientBoosting":
        preprocessor = build_tree_preprocessor(numerical_features, categorical_features)
        p = {
            "max_iter": 120,
            "learning_rate": 0.05,
            "max_depth": 5,
            "min_samples_leaf": 10,
            "random_state": random_state,
        }
        p.update(params)
        regressor = HistGradientBoostingRegressor(**p)

    elif model_name == "LightGBM":
        try:
            import lightgbm as lgb

            preprocessor = build_tree_preprocessor(
                numerical_features, categorical_features
            )
            p = {
                "n_estimators": 120,
                "learning_rate": 0.05,
                "max_depth": 5,
                "num_leaves": 31,
                "subsample": 0.85,
                "random_state": random_state,
                "verbose": -1,
            }
            p.update(params)
            regressor = lgb.LGBMRegressor(**p)
        except ImportError:
            raise ImportError("LightGBM is not installed.")

    elif model_name == "XGBoost":
        try:
            import xgboost as xgb

            preprocessor = build_tree_preprocessor(
                numerical_features, categorical_features
            )
            p = {
                "n_estimators": 120,
                "learning_rate": 0.05,
                "max_depth": 4,
                "subsample": 0.85,
                "random_state": random_state,
                "verbosity": 0,
            }
            p.update(params)
            regressor = xgb.XGBRegressor(**p)
        except ImportError:
            raise ImportError("XGBoost is not installed.")

    else:
        raise ValueError(f"Unknown model name: {model_name}")

    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )

    return pipeline
