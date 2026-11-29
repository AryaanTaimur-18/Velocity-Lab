"""
Automated unit tests specifically designed to detect temporal leakage in feature engineering.
"""

import pandas as pd
import pytest

from src.feature_engineering import build_all_engineered_features
from src.feature_selection import SELECTED_NUMERICAL_FEATURES
from src.leakage_validation import (
    run_comprehensive_leakage_audit,
    verify_feature_list_leak_free,
    verify_future_permutation_invariance,
)


@pytest.fixture
def multi_event_synthetic_df():
    """Generates synthetic multi-season sequence for permutation and leakage testing."""
    records = []
    drivers = ["driver_A", "driver_B", "driver_C", "driver_D"]
    teams = ["Team1", "Team1", "Team2", "Team2"]

    global_id = 0
    for season in [2021, 2022]:
        for rnd in range(1, 11):
            for i, d in enumerate(drivers):
                # Simulated race finish
                records.append(
                    {
                        "Season": season,
                        "Round": rnd,
                        "EventName": f"Grand_Prix_{rnd}",
                        "DriverId": d,
                        "CanonicalTeam": teams[i],
                        "GridPosition": float(i + 1),
                        "QualifyingPosition": float(i + 1),
                        "FinalPosition": float(i + 1),
                        "DNF": False,
                        "Q_Best": 80.0 + i * 0.5,
                        "HasSprint": 0,
                        "SprintPosition_Cleaned": 0.0,
                        "SprintPoints_Cleaned": 0.0,
                        "StartedFromPitLane": 0,
                        "Q2_Reached": 1,
                        "Q3_Reached": 1,
                        "Q_DeltaToPole": i * 0.5,
                    }
                )
            global_id += 1

    return pd.DataFrame(records)


def test_selected_features_have_no_forbidden_columns():
    is_clean, leaks = verify_feature_list_leak_free(SELECTED_NUMERICAL_FEATURES)
    assert is_clean is True
    assert len(leaks) == 0


def test_leakage_detection_catches_forbidden_columns():
    bad_list = ["GridPosition", "Points", "FinalPosition", "Time"]
    is_clean, leaks = verify_feature_list_leak_free(bad_list)
    assert is_clean is False
    assert set(leaks) == {"Points", "FinalPosition", "Time"}


def test_future_permutation_invariance_test(multi_event_synthetic_df):
    """Verifies that altering outcomes of future races has ZERO effect on features of earlier races."""
    is_invariant = verify_future_permutation_invariance(
        feature_builder_func=build_all_engineered_features,
        sample_df=multi_event_synthetic_df,
        target_race_idx=8,  # Test at event 8
    )
    assert is_invariant is True


def test_comprehensive_leakage_audit(multi_event_synthetic_df):
    engineered = build_all_engineered_features(multi_event_synthetic_df)
    report = run_comprehensive_leakage_audit(engineered, SELECTED_NUMERICAL_FEATURES)

    assert report["overall_leak_free"] is True
    assert report["names_clean"] is True
    assert report["career_races_monotonic"] is True
    assert report["constructor_races_monotonic"] is True
