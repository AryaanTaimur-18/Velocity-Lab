"""
F1 Racing Analytics & Prediction System - Model Evaluation Module
Calculates regression performance metrics (MAE, RMSE, R², MedAE, accuracy within tolerances),
implements cross-validation evaluation loops, and provides overfitting diagnosis.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline

from src.model_training import F1SeasonTimeSeriesSplit


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prefix: str = "",
) -> dict[str, float]:
    """
    Compute comprehensive regression metrics for F1 finishing position prediction.
    Includes MAE, RMSE, R², Median AE, and accuracy within tolerance thresholds (±1 and ±3 positions).
    """
    y_true_arr = np.asarray(y_true).ravel()
    y_pred_arr = np.asarray(y_pred).ravel()

    # Clip predictions to valid F1 finishing position range [1, 20]
    y_pred_clipped = np.clip(y_pred_arr, 1.0, 20.0)
    abs_errors = np.abs(y_true_arr - y_pred_clipped)

    mae = float(mean_absolute_error(y_true_arr, y_pred_clipped))
    rmse = float(root_mean_squared_error(y_true_arr, y_pred_clipped))
    r2 = float(r2_score(y_true_arr, y_pred_clipped))
    medae = float(median_absolute_error(y_true_arr, y_pred_clipped))

    # Domain-specific tolerance accuracy
    within_1 = float(np.mean(abs_errors <= 1.0))
    within_3 = float(np.mean(abs_errors <= 3.0))

    p = f"{prefix}_" if prefix else ""
    return {
        f"{p}MAE": round(mae, 4),
        f"{p}RMSE": round(rmse, 4),
        f"{p}R2": round(r2, 4),
        f"{p}MedAE": round(medae, 4),
        f"{p}Within_1_Acc": round(within_1, 4),
        f"{p}Within_3_Acc": round(within_3, 4),
    }


def evaluate_model_fit(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    model_name: str = "Model",
) -> dict[str, Any]:
    """
    Fit pipeline on training partition, evaluate on both train and validation partitions,
    and compute generalization gap metrics.
    """
    pipeline.fit(X_train, y_train)

    train_preds = pipeline.predict(X_train)
    val_preds = pipeline.predict(X_val)

    train_metrics = compute_regression_metrics(y_train, train_preds, prefix="Train")
    val_metrics = compute_regression_metrics(y_val, val_preds, prefix="Val")

    # Calculate generalization gap (Val MAE - Train MAE)
    gap_mae = round(val_metrics["Val_MAE"] - train_metrics["Train_MAE"], 4)
    gap_rmse = round(val_metrics["Val_RMSE"] - train_metrics["Train_RMSE"], 4)

    result = {
        "Model": model_name,
        **val_metrics,
        **train_metrics,
        "Gap_MAE": gap_mae,
        "Gap_RMSE": gap_rmse,
    }
    return result


def evaluate_cross_validation(
    pipeline_factory,
    df_train: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "FinalPosition",
    season_col: str = "Season",
    target_available_col: str = "IsTargetAvailable",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Execute time-aware expanding-window cross validation across seasons 2018–2023.
    Returns per-fold metrics DataFrame and aggregated mean/std dictionary.
    """
    cv = F1SeasonTimeSeriesSplit(season_col=season_col, min_train_seasons=1)
    fold_results = []

    fold_idx = 1
    for train_idx, val_idx in cv.split(df_train):
        fold_train_df = df_train.iloc[train_idx]
        fold_val_df = df_train.iloc[val_idx]

        # Filter out non-starters with unavailable targets
        if target_available_col in fold_train_df.columns:
            fold_train_df = fold_train_df[fold_train_df[target_available_col] == True]
        if target_available_col in fold_val_df.columns:
            fold_val_df = fold_val_df[fold_val_df[target_available_col] == True]

        X_tr = fold_train_df[feature_cols]
        y_tr = fold_train_df[target_col]
        X_va = fold_val_df[feature_cols]
        y_va = fold_val_df[target_col]

        pipe = pipeline_factory()
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_va)

        val_season = fold_val_df[season_col].iloc[0]
        train_seasons_str = (
            f"{fold_train_df[season_col].min()}–{fold_train_df[season_col].max()}"
        )

        metrics = compute_regression_metrics(y_va, preds)
        fold_results.append(
            {
                "Fold": fold_idx,
                "Train_Seasons": train_seasons_str,
                "Val_Season": val_season,
                "Train_Size": len(X_tr),
                "Val_Size": len(X_va),
                **metrics,
            }
        )
        fold_idx += 1

    df_folds = pd.DataFrame(fold_results)

    summary = {
        "CV_MAE_Mean": round(float(df_folds["MAE"].mean()), 4),
        "CV_MAE_Std": round(float(df_folds["MAE"].std()), 4),
        "CV_RMSE_Mean": round(float(df_folds["RMSE"].mean()), 4),
        "CV_RMSE_Std": round(float(df_folds["RMSE"].std()), 4),
        "CV_R2_Mean": round(float(df_folds["R2"].mean()), 4),
        "CV_MedAE_Mean": round(float(df_folds["MedAE"].mean()), 4),
        "CV_Within_1_Mean": round(float(df_folds["Within_1_Acc"].mean()), 4),
        "CV_Within_3_Mean": round(float(df_folds["Within_3_Acc"].mean()), 4),
    }

    return df_folds, summary
