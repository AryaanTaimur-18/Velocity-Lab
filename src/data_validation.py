"""
F1 Racing Analytics & Prediction System - Data Validation Module
Provides reusable data validation functions for schema, duplicate, target,
grid/qualifying position, chronological split, and temporal leakage checks.
"""

import numpy as np
import pandas as pd

LEAKAGE_COLUMNS = {
    "FinalPosition",
    "Position",
    "ClassifiedPosition",
    "Status",
    "Points",
    "Time",
    "Time_seconds",
    "DNF",
}


def validate_schema(
    df: pd.DataFrame, required_columns: list[str]
) -> tuple[bool, list[str]]:
    """Verify that all required columns are present in the DataFrame."""
    missing = [col for col in required_columns if col not in df.columns]
    return len(missing) == 0, missing


def validate_no_unexpected_duplicates(
    df: pd.DataFrame, key_cols: list[str] | None = None
) -> tuple[bool, int]:
    """Verify that there are no duplicate driver-race records."""
    if key_cols is None:
        key_cols = ["Season", "Round", "DriverId"]
    duplicates = df.duplicated(subset=key_cols, keep=False).sum()
    return bool(duplicates == 0), int(duplicates)


def validate_target_variable(
    df: pd.DataFrame,
    target_col: str = "FinalPosition",
    target_avail_col: str = "IsTargetAvailable",
) -> dict[str, any]:
    """Validate that the target variable adheres to regression boundaries (1.0 to 20.0)."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    if target_avail_col in df.columns:
        valid_subset = df[df[target_avail_col] == True]
        unavailable_count = int((df[target_avail_col] == False).sum())
    else:
        valid_subset = df[df[target_col].notna()]
        unavailable_count = int(df[target_col].isna().sum())

    values = valid_subset[target_col]
    min_val = float(values.min()) if len(values) > 0 else np.nan
    max_val = float(values.max()) if len(values) > 0 else np.nan
    is_valid_range = bool((min_val >= 1.0) and (max_val <= 20.0))
    has_no_nans_in_available = bool(values.isna().sum() == 0)

    return {
        "is_valid": bool(is_valid_range and has_no_nans_in_available),
        "min_position": min_val,
        "max_position": max_val,
        "available_count": len(values),
        "unavailable_count": unavailable_count,
        "has_no_nans_in_available": has_no_nans_in_available,
    }


def validate_grid_positions(
    df: pd.DataFrame, grid_col: str = "GridPosition"
) -> tuple[bool, dict[str, any]]:
    """Validate grid positions (0.0 for pit lane starts, 1.0 to 20.0 for grid starts)."""
    if grid_col not in df.columns:
        return False, {"error": f"Column '{grid_col}' not found"}

    valid_vals = df[grid_col].dropna()
    min_val = float(valid_vals.min())
    max_val = float(valid_vals.max())
    pit_lane_starts = int((valid_vals == 0.0).sum())
    is_valid = bool((min_val >= 0.0) and (max_val <= 20.0))

    return is_valid, {
        "min": min_val,
        "max": max_val,
        "pit_lane_starts": pit_lane_starts,
        "nan_count": int(df[grid_col].isna().sum()),
    }


def validate_qualifying_positions(
    df: pd.DataFrame, qual_col: str = "QualifyingPosition"
) -> tuple[bool, dict[str, any]]:
    """Validate qualifying positions (1.0 to 20.0)."""
    if qual_col not in df.columns:
        return False, {"error": f"Column '{qual_col}' not found"}

    valid_vals = df[qual_col].dropna()
    min_val = float(valid_vals.min())
    max_val = float(valid_vals.max())
    is_valid = bool((min_val >= 1.0) and (max_val <= 20.0))

    return is_valid, {
        "min": min_val,
        "max": max_val,
        "nan_count": int(df[qual_col].isna().sum()),
    }


def validate_temporal_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    season_col: str = "Season",
    strict_full_history: bool = False,
) -> dict[str, any]:
    """Validate strict chronological separation between train, validation, and test datasets."""
    train_seasons = {int(s) for s in train_df[season_col].unique()}
    val_seasons = {int(s) for s in val_df[season_col].unique()}
    test_seasons = {int(s) for s in test_df[season_col].unique()}

    train_val_overlap = train_seasons.intersection(val_seasons)
    train_test_overlap = train_seasons.intersection(test_seasons)
    val_test_overlap = val_seasons.intersection(test_seasons)

    allowed_train = {2018, 2019, 2020, 2021, 2022, 2023}
    allowed_val = {2024}
    allowed_test = {2025}

    if strict_full_history:
        season_match = (
            (train_seasons == allowed_train)
            and (val_seasons == allowed_val)
            and (test_seasons == allowed_test)
        )
    else:
        season_match = (
            train_seasons.issubset(allowed_train)
            and val_seasons.issubset(allowed_val)
            and test_seasons.issubset(allowed_test)
        )

    is_chronological = bool(
        season_match
        and (len(train_val_overlap) == 0)
        and (len(train_test_overlap) == 0)
        and (len(val_test_overlap) == 0)
    )

    return {
        "is_valid": is_chronological,
        "train_seasons": sorted(train_seasons),
        "val_seasons": sorted(val_seasons),
        "test_seasons": sorted(test_seasons),
        "overlaps": {
            "train_val": sorted(train_val_overlap),
            "train_test": sorted(train_test_overlap),
            "val_test": sorted(val_test_overlap),
        },
    }


def validate_no_leakage(feature_list: list[str]) -> tuple[bool, list[str]]:
    """Check that no forbidden post-race or mid-race columns exist in the feature list."""
    leaked = [col for col in feature_list if col in LEAKAGE_COLUMNS]
    return len(leaked) == 0, leaked


def run_full_validation_suite(df: pd.DataFrame) -> dict[str, any]:
    """Execute complete validation suite on the cleaned F1 dataset."""
    schema_ok, missing_cols = validate_schema(
        df, ["Season", "Round", "DriverId", "TeamId", "FinalPosition", "GridPosition"]
    )
    dup_ok, dup_count = validate_no_unexpected_duplicates(df)
    target_report = validate_target_variable(df)
    grid_ok, grid_report = validate_grid_positions(df)
    qual_ok, qual_report = validate_qualifying_positions(df)

    overall_valid = (
        schema_ok and dup_ok and target_report["is_valid"] and grid_ok and qual_ok
    )

    return {
        "overall_valid": overall_valid,
        "schema_valid": schema_ok,
        "missing_columns": missing_cols,
        "duplicate_count": dup_count,
        "target_validation": target_report,
        "grid_validation": grid_report,
        "qualifying_validation": qual_report,
        "total_rows": len(df),
    }
