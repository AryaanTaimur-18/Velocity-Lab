"""
Unit tests for data validation module (src/data_validation.py).
"""

import numpy as np
import pandas as pd
import pytest

from src.data_validation import (
    run_full_validation_suite,
    validate_grid_positions,
    validate_no_leakage,
    validate_no_unexpected_duplicates,
    validate_qualifying_positions,
    validate_schema,
    validate_target_variable,
    validate_temporal_split,
)


@pytest.fixture
def sample_valid_df():
    return pd.DataFrame(
        {
            "Season": [2021, 2021, 2021],
            "Round": [1, 1, 1],
            "DriverId": ["hamilton", "verstappen", "bottas"],
            "TeamId": ["mercedes", "red_bull", "mercedes"],
            "FinalPosition": [1.0, 2.0, 3.0],
            "GridPosition": [2.0, 1.0, 3.0],
            "QualifyingPosition": [2.0, 1.0, 3.0],
            "IsTargetAvailable": [True, True, True],
        }
    )


def test_validate_schema_success(sample_valid_df):
    is_valid, missing = validate_schema(
        sample_valid_df, ["Season", "Round", "DriverId"]
    )
    assert is_valid is True
    assert len(missing) == 0


def test_validate_schema_failure(sample_valid_df):
    is_valid, missing = validate_schema(sample_valid_df, ["NonExistentCol"])
    assert is_valid is False
    assert "NonExistentCol" in missing


def test_validate_no_unexpected_duplicates_clean(sample_valid_df):
    is_valid, dup_count = validate_no_unexpected_duplicates(sample_valid_df)
    assert is_valid is True
    assert dup_count == 0


def test_validate_no_unexpected_duplicates_detected(sample_valid_df):
    dup_df = pd.concat([sample_valid_df, sample_valid_df.iloc[[0]]], ignore_index=True)
    is_valid, dup_count = validate_no_unexpected_duplicates(dup_df)
    assert is_valid is False
    assert dup_count == 2


def test_validate_target_variable_valid(sample_valid_df):
    report = validate_target_variable(sample_valid_df)
    assert report["is_valid"] is True
    assert report["min_position"] == 1.0
    assert report["max_position"] == 3.0
    assert report["available_count"] == 3
    assert report["unavailable_count"] == 0


def test_validate_target_variable_with_unavailable():
    df = pd.DataFrame(
        {
            "FinalPosition": [1.0, np.nan],
            "IsTargetAvailable": [True, False],
        }
    )
    report = validate_target_variable(df)
    assert report["is_valid"] is True
    assert report["available_count"] == 1
    assert report["unavailable_count"] == 1


def test_validate_target_variable_out_of_bounds():
    df = pd.DataFrame(
        {
            "FinalPosition": [0.0, 25.0],
            "IsTargetAvailable": [True, True],
        }
    )
    report = validate_target_variable(df)
    assert report["is_valid"] is False


def test_validate_grid_positions(sample_valid_df):
    is_valid, report = validate_grid_positions(sample_valid_df)
    assert is_valid is True
    assert report["min"] == 1.0
    assert report["max"] == 3.0
    assert report["pit_lane_starts"] == 0


def test_validate_grid_positions_pit_lane():
    df = pd.DataFrame({"GridPosition": [0.0, 5.0, 20.0]})
    is_valid, report = validate_grid_positions(df)
    assert is_valid is True
    assert report["pit_lane_starts"] == 1


def test_validate_qualifying_positions(sample_valid_df):
    is_valid, report = validate_qualifying_positions(sample_valid_df)
    assert is_valid is True
    assert report["min"] == 1.0
    assert report["max"] == 3.0


def test_validate_temporal_split():
    train = pd.DataFrame({"Season": [2018, 2019, 2020, 2021, 2022, 2023]})
    val = pd.DataFrame({"Season": [2024]})
    test = pd.DataFrame({"Season": [2025]})

    res = validate_temporal_split(train, val, test)
    assert res["is_valid"] is True
    assert len(res["overlaps"]["train_val"]) == 0
    assert len(res["overlaps"]["train_test"]) == 0


def test_validate_temporal_split_overlap():
    train = pd.DataFrame({"Season": [2018, 2024]})  # Leaked 2024 into train
    val = pd.DataFrame({"Season": [2024]})
    test = pd.DataFrame({"Season": [2025]})

    res = validate_temporal_split(train, val, test)
    assert res["is_valid"] is False
    assert 2024 in res["overlaps"]["train_val"]


def test_validate_no_leakage():
    clean_features = ["GridPosition", "QualifyingPosition", "Q_DeltaToPole"]
    is_clean, leaks = validate_no_leakage(clean_features)
    assert is_clean is True
    assert len(leaks) == 0

    leaked_features = ["GridPosition", "FinalPosition", "Points", "DNF"]
    is_clean, leaks = validate_no_leakage(leaked_features)
    assert is_clean is False
    assert set(leaks) == {"FinalPosition", "Points", "DNF"}


def test_run_full_validation_suite(sample_valid_df):
    report = run_full_validation_suite(sample_valid_df)
    assert report["overall_valid"] is True
    assert report["total_rows"] == 3
    assert report["duplicate_count"] == 0
