"""
F1 Racing Analytics & Prediction System - Phase 7 Final Evaluation Runner
Conducts the definitive final test evaluation on the untouched 2025 dataset,
benchmarks baselines, computes post-processing impacts, executes explainability analysis,
and packages final models and test predictions.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from src.feature_selection import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
)
from src.model_explainability import (
    compute_permutation_feature_importance,
    compute_shap_linear_values,
    extract_linear_coefficients,
)
from src.model_optimization import load_candidate_model, save_candidate_model
from src.model_training import get_model_pipeline

DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
FINAL_MODEL_DIR = MODELS_DIR / "final_model"


def compute_metrics_extended(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute regression metrics including ±1, ±2, and ±3 position tolerances."""
    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_pred).ravel()
    abs_err = np.abs(y_t - y_p)

    return {
        "MAE": round(float(mean_absolute_error(y_t, y_p)), 4),
        "RMSE": round(float(root_mean_squared_error(y_t, y_p)), 4),
        "R2": round(float(r2_score(y_t, y_p)), 4),
        "MedAE": round(float(median_absolute_error(y_t, y_p)), 4),
        "Within_1_Acc": round(float(np.mean(abs_err <= 1.0)), 4),
        "Within_2_Acc": round(float(np.mean(abs_err <= 2.0)), 4),
        "Within_3_Acc": round(float(np.mean(abs_err <= 3.0)), 4),
    }


def main():
    print("=" * 75)
    print("PHASE 7: FINAL MODEL EVALUATION, EXPLAINABILITY & INTERPRETATION")
    print("=" * 75)

    FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Partitions
    print("\n1. Loading partitioned datasets...")
    df_train = pd.read_csv(DATA_DIR / "train_features.csv")
    df_val = pd.read_csv(DATA_DIR / "val_features.csv")
    df_test = pd.read_csv(DATA_DIR / "test_features.csv")

    # Filter out non-starters with unavailable targets
    df_train_valid = df_train[df_train["IsTargetAvailable"] == True].copy()
    df_val_valid = df_val[df_val["IsTargetAvailable"] == True].copy()
    df_test_valid = df_test[df_test["IsTargetAvailable"] == True].copy()

    print(f"  Training Set (2018–2023):  {len(df_train_valid)} valid records")
    print(f"  Validation Set (2024):      {len(df_val_valid)} valid records")
    print(
        f"  Final Test Set (2025):      {len(df_test_valid)} valid records across {df_test_valid['Round'].nunique()} Grand Prix events"
    )

    features = SELECTED_NUMERICAL_FEATURES + SELECTED_CATEGORICAL_FEATURES
    features_with_meta = list(dict.fromkeys(features + ["Season"]))
    target_col = "FinalPosition"

    y_train = df_train_valid[target_col].reset_index(drop=True)
    X_test = df_test_valid[features_with_meta].reset_index(drop=True)
    y_test = df_test_valid[target_col].reset_index(drop=True)

    # Combined Train + Val (2018–2024) for refitted production pipeline
    df_train_val = pd.concat([df_train_valid, df_val_valid], ignore_index=True)
    X_train_val = df_train_val[features_with_meta].reset_index(drop=True)
    y_train_val = df_train_val[target_col].reset_index(drop=True)

    # 2. Load Frozen Phase 6 Candidate Model
    print("\n2. Loading frozen Phase 6 Candidate Model...")
    cand_model_path = MODELS_DIR / "candidate_model.pkl"
    frozen_pipeline, frozen_meta = load_candidate_model(cand_model_path)
    print(f"  Loaded model: {frozen_meta.get('variant', 'Ridge_Tuned')}")
    print(f"  Best params:  {frozen_meta.get('best_params', {})}")

    # 3. Evaluate Baselines on 2025 Test Set
    print("\n3. Evaluating Baselines on 2025 Test Set...")
    mean_val = float(y_train.mean())
    median_val = float(y_train.median())

    pred_mean = np.full(len(y_test), mean_val)
    pred_median = np.full(len(y_test), median_val)
    pred_grid = df_test_valid["GridPosition"].values

    metrics_mean = compute_metrics_extended(y_test, pred_mean)
    metrics_median = compute_metrics_extended(y_test, pred_median)
    metrics_grid = compute_metrics_extended(y_test, pred_grid)

    print(
        f"  Baseline DummyMean:   MAE = {metrics_mean['MAE']:.4f} | RMSE = {metrics_mean['RMSE']:.4f} | R² = {metrics_mean['R2']:.4f}"
    )
    print(
        f"  Baseline DummyMedian: MAE = {metrics_median['MAE']:.4f} | RMSE = {metrics_median['RMSE']:.4f} | R² = {metrics_median['R2']:.4f}"
    )
    print(
        f"  Baseline GridPosition:MAE = {metrics_grid['MAE']:.4f} | RMSE = {metrics_grid['RMSE']:.4f} | R² = {metrics_grid['R2']:.4f}"
    )

    # 4. Evaluate Frozen Candidate Model (Trained on 2018–2023) on 2025 Test Set
    print(
        "\n4. Evaluating Frozen Candidate Model (Train 2018–2023) on 2025 Test Set..."
    )
    raw_preds_frozen = frozen_pipeline.predict(X_test)
    clipped_preds_frozen = np.clip(raw_preds_frozen, 1.0, 20.0)
    rounded_preds_frozen = np.round(clipped_preds_frozen)

    metrics_frozen_raw = compute_metrics_extended(y_test, raw_preds_frozen)
    metrics_frozen_clipped = compute_metrics_extended(y_test, clipped_preds_frozen)
    metrics_frozen_rounded = compute_metrics_extended(y_test, rounded_preds_frozen)

    print(
        f"  Frozen Candidate (Raw):     MAE = {metrics_frozen_raw['MAE']:.4f} | RMSE = {metrics_frozen_raw['RMSE']:.4f} | R² = {metrics_frozen_raw['R2']:.4f} | MedAE = {metrics_frozen_raw['MedAE']:.4f}"
    )
    print(
        f"  Frozen Candidate (Clipped): MAE = {metrics_frozen_clipped['MAE']:.4f} | RMSE = {metrics_frozen_clipped['RMSE']:.4f} | R² = {metrics_frozen_clipped['R2']:.4f} | MedAE = {metrics_frozen_clipped['MedAE']:.4f}"
    )
    print(
        f"  Frozen Candidate (Rounded): MAE = {metrics_frozen_rounded['MAE']:.4f} | RMSE = {metrics_frozen_rounded['RMSE']:.4f} | R² = {metrics_frozen_rounded['R2']:.4f} | MedAE = {metrics_frozen_rounded['MedAE']:.4f}"
    )

    # 5. Fit & Evaluate Refitted Production Model (Train 2018–2024) on 2025 Test Set
    print("\n5. Refitting Production Pipeline on Combined 2018–2024 Data...")
    best_params = frozen_meta.get("best_params", {})
    # Strip 'regressor__' prefix if necessary
    reg_params = {k.replace("regressor__", ""): v for k, v in best_params.items()}

    final_pipeline = get_model_pipeline("Ridge", model_params=reg_params)
    final_pipeline.fit(X_train_val, y_train_val)

    raw_preds_final = final_pipeline.predict(X_test)
    clipped_preds_final = np.clip(raw_preds_final, 1.0, 20.0)
    rounded_preds_final = np.round(clipped_preds_final)

    metrics_final_raw = compute_metrics_extended(y_test, raw_preds_final)
    metrics_final_clipped = compute_metrics_extended(y_test, clipped_preds_final)
    metrics_final_rounded = compute_metrics_extended(y_test, rounded_preds_final)

    print(
        f"  Refitted Pipeline (Raw):     MAE = {metrics_final_raw['MAE']:.4f} | RMSE = {metrics_final_raw['RMSE']:.4f} | R² = {metrics_final_raw['R2']:.4f} | MedAE = {metrics_final_raw['MedAE']:.4f}"
    )
    print(
        f"  Refitted Pipeline (Clipped): MAE = {metrics_final_clipped['MAE']:.4f} | RMSE = {metrics_final_clipped['RMSE']:.4f} | R² = {metrics_final_clipped['R2']:.4f} | MedAE = {metrics_final_clipped['MedAE']:.4f}"
    )
    print(
        f"  Refitted Pipeline (Rounded): MAE = {metrics_final_rounded['MAE']:.4f} | RMSE = {metrics_final_rounded['RMSE']:.4f} | R² = {metrics_final_rounded['R2']:.4f} | MedAE = {metrics_final_rounded['MedAE']:.4f}"
    )

    # Serialize Refitted Final Pipeline
    final_model_save_path = FINAL_MODEL_DIR / "final_pipeline.pkl"
    final_meta = {
        "model_name": "Ridge_Production_Final",
        "training_data": "2018–2024 (Train + Val)",
        "records_trained": len(X_train_val),
        "best_hyperparameters": best_params,
        "frozen_candidate_test_metrics": metrics_frozen_clipped,
        "refitted_model_test_metrics": metrics_final_clipped,
        "features_used": features,
    }
    save_candidate_model(final_pipeline, final_model_save_path, metadata=final_meta)

    # 6. Build Master Metrics Comparison Table
    print("\n6. Compiling final metrics comparison table...")
    all_metrics = [
        {"Model": "DummyMean Baseline", "Training": "2018–2023", **metrics_mean},
        {"Model": "DummyMedian Baseline", "Training": "2018–2023", **metrics_median},
        {
            "Model": "GridPosition Baseline",
            "Training": "None (Pre-Race Grid)",
            **metrics_grid,
        },
        {
            "Model": "Phase 6 Candidate (Raw)",
            "Training": "2018–2023",
            **metrics_frozen_raw,
        },
        {
            "Model": "Phase 6 Candidate (Clipped [1,20])",
            "Training": "2018–2023",
            **metrics_frozen_clipped,
        },
        {
            "Model": "Phase 6 Candidate (Rounded)",
            "Training": "2018–2023",
            **metrics_frozen_rounded,
        },
        {
            "Model": "Refitted Pipeline (Raw)",
            "Training": "2018–2024",
            **metrics_final_raw,
        },
        {
            "Model": "Refitted Pipeline (Clipped [1,20])",
            "Training": "2018–2024",
            **metrics_final_clipped,
        },
        {
            "Model": "Refitted Pipeline (Rounded)",
            "Training": "2018–2024",
            **metrics_final_rounded,
        },
    ]
    df_metrics = pd.DataFrame(all_metrics)
    metrics_csv_path = REPORTS_DIR / "final_test_metrics.csv"
    df_metrics.to_csv(metrics_csv_path, index=False)
    print(f"  Saved final test metrics to: {metrics_csv_path}")

    # 7. Build Full 2025 Test Predictions Dataset
    print("\n7. Exporting granular 2025 test predictions...")
    chosen_preds = clipped_preds_final
    abs_errors = np.abs(y_test.values - chosen_preds)

    df_preds_export = df_test_valid.copy()
    df_preds_export["PredictedPosition"] = np.round(chosen_preds, 4)
    df_preds_export["RawPrediction"] = np.round(raw_preds_final, 4)
    df_preds_export["RoundedPrediction"] = np.round(rounded_preds_final).astype(int)
    df_preds_export["PredictionError"] = np.round(
        y_test.values - chosen_preds, 4
    )  # Residual: actual - pred
    df_preds_export["AbsError"] = np.round(abs_errors, 4)
    df_preds_export["Within_1"] = (abs_errors <= 1.0).astype(int)
    df_preds_export["Within_2"] = (abs_errors <= 2.0).astype(int)
    df_preds_export["Within_3"] = (abs_errors <= 3.0).astype(int)

    output_cols = [
        "Season",
        "Round",
        "EventName",
        "DriverNumber",
        "Abbreviation",
        "FullName",
        "CanonicalTeam",
        "GridPosition",
        "QualifyingPosition",
        "FinalPosition",
        "PredictedPosition",
        "RawPrediction",
        "RoundedPrediction",
        "PredictionError",
        "AbsError",
        "Within_1",
        "Within_2",
        "Within_3",
        "Status",
        "DNF",
    ]
    df_preds_export = (
        df_preds_export[output_cols]
        .sort_values(by=["Round", "FinalPosition"])
        .reset_index(drop=True)
    )
    preds_csv_path = REPORTS_DIR / "final_test_predictions.csv"
    df_preds_export.to_csv(preds_csv_path, index=False)
    print(
        f"  Saved granular test predictions ({len(df_preds_export)} rows) to: {preds_csv_path}"
    )

    # 8. Model Explainability & Feature Attribution
    print(
        "\n8. Computing explainability metrics (Permutation Importance, Coefficients, SHAP)..."
    )
    df_perm = compute_permutation_feature_importance(
        final_pipeline, X_test, y_test, n_repeats=10, random_state=42
    )
    perm_path = REPORTS_DIR / "test_permutation_importance.csv"
    df_perm.to_csv(perm_path, index=False)
    print(f"  Top 5 Permutation Features: {list(df_perm['Feature'].head(5))}")

    df_coef = extract_linear_coefficients(final_pipeline, features_with_meta)
    coef_path = REPORTS_DIR / "final_model_coefficients.csv"
    df_coef.to_csv(coef_path, index=False)
    print(
        f"  Top 5 Absolute Coefficients: {list(df_coef['Transformed_Feature'].head(5))}"
    )

    # Compute SHAP on a representative subset of test data
    _shap_vals, _X_trans, _feat_names = compute_shap_linear_values(
        final_pipeline, X_train_val.head(300), X_test
    )
    print(
        "  SHAP linear explanation values successfully calculated for 2025 test dataset."
    )

    # 9. Case Studies for Representative Predictions
    print("\n9. Extracting representative case studies...")
    # Best prediction (min error)
    best_idx = int(np.argmin(abs_errors))
    # Median prediction
    median_idx = int(np.argsort(abs_errors)[len(abs_errors) // 2])
    # Worst prediction (max error)
    worst_idx = int(np.argmax(abs_errors))

    case_studies = {
        "Best_Case": {
            "Driver": df_preds_export.iloc[best_idx]["FullName"],
            "Event": df_preds_export.iloc[best_idx]["EventName"],
            "Grid": float(df_preds_export.iloc[best_idx]["GridPosition"]),
            "Actual": float(df_preds_export.iloc[best_idx]["FinalPosition"]),
            "Predicted": float(df_preds_export.iloc[best_idx]["PredictedPosition"]),
            "Error": float(df_preds_export.iloc[best_idx]["AbsError"]),
            "Status": str(df_preds_export.iloc[best_idx]["Status"]),
        },
        "Median_Case": {
            "Driver": df_preds_export.iloc[median_idx]["FullName"],
            "Event": df_preds_export.iloc[median_idx]["EventName"],
            "Grid": float(df_preds_export.iloc[median_idx]["GridPosition"]),
            "Actual": float(df_preds_export.iloc[median_idx]["FinalPosition"]),
            "Predicted": float(df_preds_export.iloc[median_idx]["PredictedPosition"]),
            "Error": float(df_preds_export.iloc[median_idx]["AbsError"]),
            "Status": str(df_preds_export.iloc[median_idx]["Status"]),
        },
        "Worst_Case": {
            "Driver": df_preds_export.iloc[worst_idx]["FullName"],
            "Event": df_preds_export.iloc[worst_idx]["EventName"],
            "Grid": float(df_preds_export.iloc[worst_idx]["GridPosition"]),
            "Actual": float(df_preds_export.iloc[worst_idx]["FinalPosition"]),
            "Predicted": float(df_preds_export.iloc[worst_idx]["PredictedPosition"]),
            "Error": float(df_preds_export.iloc[worst_idx]["AbsError"]),
            "Status": str(df_preds_export.iloc[worst_idx]["Status"]),
        },
    }
    case_path = REPORTS_DIR / "case_studies.json"
    with open(case_path, "w") as f:
        json.dump(case_studies, f, indent=2)
    print(f"  Saved case studies to: {case_path}")

    print("\n" + "=" * 75)
    print("PHASE 7 BENCHMARK EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 75)


if __name__ == "__main__":
    main()
