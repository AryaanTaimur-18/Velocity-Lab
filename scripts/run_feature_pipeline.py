"""
Script to execute the complete Phase 5 feature engineering and export pipeline.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.feature_engineering import build_all_engineered_features
from src.feature_selection import (
    SELECTED_NUMERICAL_FEATURES,
    build_comprehensive_feature_dictionary,
)
from src.leakage_validation import run_comprehensive_leakage_audit


def main():
    cleaned_path = Path("data/interim/cleaned_f1_data.csv")
    print(f"Loading cleaned dataset from {cleaned_path}...")
    df = pd.read_csv(cleaned_path)

    print("Building all engineered features across 2018–2025...")
    df_engineered = build_all_engineered_features(df)

    print("Executing temporal leakage validation audit...")
    audit = run_comprehensive_leakage_audit(df_engineered, SELECTED_NUMERICAL_FEATURES)
    if not audit["overall_leak_free"]:
        raise ValueError(f"Temporal leakage detected: {audit}")
    print("Leakage validation audit PASSED: Zero temporal leakage detected.")

    # Chronological partition
    train_feat = df_engineered[df_engineered["Season"].between(2018, 2023)].copy()
    val_feat = df_engineered[df_engineered["Season"] == 2024].copy()
    test_feat = df_engineered[df_engineered["Season"] == 2025].copy()

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    master_path = out_dir / "engineered_features.csv"
    train_path = out_dir / "train_features.csv"
    val_path = out_dir / "val_features.csv"
    test_path = out_dir / "test_features.csv"
    dict_path = out_dir / "feature_dictionary.csv"

    df_engineered.to_csv(master_path, index=False)
    train_feat.to_csv(train_path, index=False)
    val_feat.to_csv(val_path, index=False)
    test_feat.to_csv(test_path, index=False)

    feat_dict = build_comprehensive_feature_dictionary()
    feat_dict.to_csv(dict_path, index=False)

    print(
        f"Exported Master Engineered Features: {df_engineered.shape[0]} rows, {df_engineered.shape[1]} cols -> {master_path}"
    )
    print(
        f"Exported Train Split (2018–2023):    {train_feat.shape[0]} rows -> {train_path}"
    )
    print(
        f"Exported Val Split (2024):           {val_feat.shape[0]} rows -> {val_path}"
    )
    print(
        f"Exported Test Split (2025):          {test_feat.shape[0]} rows -> {test_path}"
    )
    print(
        f"Exported Feature Dictionary:         {len(feat_dict)} entries -> {dict_path}"
    )


if __name__ == "__main__":
    main()
