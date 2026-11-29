"""
F1 Racing Analytics & Prediction System - Phase 6 Model Benchmark Runner
Executes expanding-window cross-validation and 2024 validation evaluation across all
model families, performs hyperparameter optimization, and serializes the candidate model.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.feature_selection import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
)
from src.model_evaluation import (
    evaluate_cross_validation,
    evaluate_model_fit,
)
from src.model_optimization import (
    optimize_model_hyperparameters,
    save_candidate_model,
)
from src.model_training import (
    get_model_pipeline,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"


def main():
    print("=" * 70)
    print("PHASE 6: MACHINE LEARNING MODEL BENCHMARK & OPTIMIZATION")
    print("=" * 70)

    # 1. Load engineered feature partitions
    train_path = DATA_DIR / "train_features.csv"
    val_path = DATA_DIR / "val_features.csv"

    print(f"Loading training data from {train_path}...")
    df_train = pd.read_csv(train_path)
    print(f"Loading validation data from {val_path}...")
    df_val = pd.read_csv(val_path)

    # Filter for valid targets (excludes 2 DNS non-starters)
    df_train_valid = df_train[df_train["IsTargetAvailable"] == True].copy()
    df_val_valid = df_val[df_val["IsTargetAvailable"] == True].copy()

    print(f"Valid Training records (2018–2023): {len(df_train_valid)}")
    print(f"Valid Validation records (2024): {len(df_val_valid)}")

    features = SELECTED_NUMERICAL_FEATURES + SELECTED_CATEGORICAL_FEATURES
    features_with_meta = list(dict.fromkeys(features + ["Season"]))
    target_col = "FinalPosition"

    X_train = df_train_valid[features_with_meta].reset_index(drop=True)
    y_train = df_train_valid[target_col].reset_index(drop=True)
    X_val = df_val_valid[features_with_meta].reset_index(drop=True)
    y_val = df_val_valid[target_col].reset_index(drop=True)

    # Models to benchmark
    model_families = [
        "DummyMean",
        "DummyMedian",
        "LinearRegression",
        "Ridge",
        "RandomForest",
        "ExtraTrees",
        "GradientBoosting",
        "HistGradientBoosting",
        "LightGBM",
        "XGBoost",
    ]

    print("\n" + "-" * 70)
    print("1. EVALUATING BASELINE & UNTUNED MODELS (CV + 2024 VALIDATION)")
    print("-" * 70)

    benchmark_rows = []
    cv_fold_records = {}

    for model_name in model_families:
        print(f"\nEvaluating: {model_name}...")

        # A. 5-Fold Expanding-Window Cross-Validation (2018–2023)
        df_folds, cv_summary = evaluate_cross_validation(
            pipeline_factory=lambda m=model_name: get_model_pipeline(m),
            df_train=df_train_valid,
            feature_cols=features,
            target_col=target_col,
            season_col="Season",
        )
        cv_fold_records[model_name] = df_folds.to_dict(orient="records")

        # B. Train on Full Training Set (2018–2023), Evaluate on 2024 Validation Set
        pipe = get_model_pipeline(model_name)
        fit_results = evaluate_model_fit(
            pipeline=pipe,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            model_name=model_name,
        )

        row = {
            "Model": model_name,
            "CV_MAE_Mean": cv_summary["CV_MAE_Mean"],
            "CV_MAE_Std": cv_summary["CV_MAE_Std"],
            "CV_RMSE_Mean": cv_summary["CV_RMSE_Mean"],
            "CV_R2_Mean": cv_summary["CV_R2_Mean"],
            "CV_Within_1_Mean": cv_summary["CV_Within_1_Mean"],
            "CV_Within_3_Mean": cv_summary["CV_Within_3_Mean"],
            "Val_MAE": fit_results["Val_MAE"],
            "Val_RMSE": fit_results["Val_RMSE"],
            "Val_R2": fit_results["Val_R2"],
            "Val_MedAE": fit_results["Val_MedAE"],
            "Val_Within_1_Acc": fit_results["Val_Within_1_Acc"],
            "Val_Within_3_Acc": fit_results["Val_Within_3_Acc"],
            "Train_MAE": fit_results["Train_MAE"],
            "Train_RMSE": fit_results["Train_RMSE"],
            "Train_R2": fit_results["Train_R2"],
            "Gap_MAE": fit_results["Gap_MAE"],
        }
        benchmark_rows.append(row)
        print(
            f" -> CV MAE: {cv_summary['CV_MAE_Mean']:.4f} ± {cv_summary['CV_MAE_Std']:.4f} | Val MAE: {fit_results['Val_MAE']:.4f} | Val R²: {fit_results['Val_R2']:.4f} | Gap: {fit_results['Gap_MAE']:.4f}"
        )

    df_benchmark = (
        pd.DataFrame(benchmark_rows).sort_values(by="Val_MAE").reset_index(drop=True)
    )
    benchmark_csv_path = REPORTS_DIR / "model_comparison.csv"
    df_benchmark.to_csv(benchmark_csv_path, index=False)
    print(f"\nBaseline benchmark table saved to: {benchmark_csv_path}")

    # Save detailed fold history
    fold_history_path = REPORTS_DIR / "cross_validation_folds.json"
    with open(fold_history_path, "w") as f:
        json.dump(cv_fold_records, f, indent=2)
    print(f"Detailed CV folds saved to: {fold_history_path}")

    # 2. Hyperparameter Optimization for top candidates
    print("\n" + "-" * 70)
    print("2. HYPERPARAMETER OPTIMIZATION (RANDOMIZED SEARCH VIA TIME-AWARE CV)")
    print("-" * 70)

    tuning_candidates = [
        "Ridge",
        "GradientBoosting",
        "HistGradientBoosting",
        "LightGBM",
    ]
    tuning_results = []
    tuned_models = {}

    for cand in tuning_candidates:
        print(f"\nTuning {cand} with 25 random draws across 5 temporal folds...")
        best_pipe, best_params, best_cv_mae = optimize_model_hyperparameters(
            model_name=cand,
            df_train=df_train_valid,
            feature_cols=features_with_meta,
            target_col=target_col,
            n_iter=25,
            random_state=42,
        )

        # Evaluate tuned pipeline on 2024 validation set
        fit_results = evaluate_model_fit(
            pipeline=best_pipe,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            model_name=f"{cand}_Tuned",
        )

        tuned_models[cand] = {
            "pipeline": best_pipe,
            "params": best_params,
            "results": fit_results,
            "cv_mae": best_cv_mae,
        }

        tuning_results.append(
            {
                "Model": f"{cand}_Tuned",
                "Best_CV_MAE": round(best_cv_mae, 4),
                "Val_MAE": fit_results["Val_MAE"],
                "Val_RMSE": fit_results["Val_RMSE"],
                "Val_R2": fit_results["Val_R2"],
                "Val_MedAE": fit_results["Val_MedAE"],
                "Val_Within_1_Acc": fit_results["Val_Within_1_Acc"],
                "Val_Within_3_Acc": fit_results["Val_Within_3_Acc"],
                "Train_MAE": fit_results["Train_MAE"],
                "Gap_MAE": fit_results["Gap_MAE"],
                "Best_Params": json.dumps(best_params),
            }
        )
        print(
            f" -> Best CV MAE: {best_cv_mae:.4f} | Val MAE: {fit_results['Val_MAE']:.4f} | Val R²: {fit_results['Val_R2']:.4f}"
        )

    df_tuning = (
        pd.DataFrame(tuning_results).sort_values(by="Val_MAE").reset_index(drop=True)
    )
    tuning_csv_path = REPORTS_DIR / "hyperparameter_results.csv"
    df_tuning.to_csv(tuning_csv_path, index=False)
    print(f"\nTuning results saved to: {tuning_csv_path}")

    # 3. Candidate Model Selection & Serialization
    print("\n" + "-" * 70)
    print("3. CANDIDATE MODEL SELECTION & SERIALIZATION")
    print("-" * 70)

    # Determine overall winner
    # We compare top tuned models and baseline winners
    best_tuned_name = df_tuning.iloc[0]["Model"].replace("_Tuned", "")
    best_candidate_pipeline = tuned_models[best_tuned_name]["pipeline"]
    best_candidate_meta = {
        "model_name": best_tuned_name,
        "variant": f"{best_tuned_name}_Tuned",
        "best_params": tuned_models[best_tuned_name]["params"],
        "cv_mae": tuned_models[best_tuned_name]["cv_mae"],
        "validation_metrics": tuned_models[best_tuned_name]["results"],
        "numerical_features": SELECTED_NUMERICAL_FEATURES,
        "categorical_features": SELECTED_CATEGORICAL_FEATURES,
        "target": target_col,
        "training_seasons": "2018–2023",
        "validation_season": "2024",
        "test_season": "2025 (Untouched)",
    }

    model_save_path = MODELS_DIR / "candidate_model.pkl"
    save_candidate_model(
        best_candidate_pipeline, model_save_path, metadata=best_candidate_meta
    )

    # Also save metadata as JSON for reporting
    meta_json_path = MODELS_DIR / "candidate_model_metadata.json"
    with open(meta_json_path, "w") as f:
        json.dump(best_candidate_meta, f, indent=2)
    print(f"Candidate model metadata saved to: {meta_json_path}")

    print("\n" + "=" * 70)
    print("PHASE 6 BENCHMARK EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
