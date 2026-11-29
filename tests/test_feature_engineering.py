"""
Unit tests for Feature Engineering Module (src/feature_engineering.py).
"""

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    add_global_event_id,
    build_all_engineered_features,
    engineer_constructor_historical_features,
    engineer_driver_historical_features,
    engineer_grid_and_qualifying_features,
    engineer_teammate_relative_features,
)


@pytest.fixture
def sample_race_history_df():
    """Generates a miniature multi-race sequence to verify shifting and rolling operations."""
    rows = []
    # 3 consecutive races
    # Race 1
    rows.append(
        {
            "Season": 2021,
            "Round": 1,
            "EventName": "Bahrain GP",
            "CanonicalTeam": "Mercedes",
            "DriverId": "hamilton",
            "GridPosition": 2.0,
            "QualifyingPosition": 2.0,
            "FinalPosition": 1.0,
            "DNF": False,
            "Q_Best": 89.5,
            "HasSprint": 0,
            "SprintPosition_Cleaned": 0.0,
            "SprintPoints_Cleaned": 0.0,
            "StartedFromPitLane": 0,
            "Q2_Reached": 1,
            "Q3_Reached": 1,
            "Q_DeltaToPole": 0.5,
        }
    )
    rows.append(
        {
            "Season": 2021,
            "Round": 1,
            "EventName": "Bahrain GP",
            "CanonicalTeam": "Mercedes",
            "DriverId": "bottas",
            "GridPosition": 3.0,
            "QualifyingPosition": 3.0,
            "FinalPosition": 3.0,
            "DNF": False,
            "Q_Best": 89.8,
            "HasSprint": 0,
            "SprintPosition_Cleaned": 0.0,
            "SprintPoints_Cleaned": 0.0,
            "StartedFromPitLane": 0,
            "Q2_Reached": 1,
            "Q3_Reached": 1,
            "Q_DeltaToPole": 0.8,
        }
    )
    # Race 2
    rows.append(
        {
            "Season": 2021,
            "Round": 2,
            "EventName": "Imola GP",
            "CanonicalTeam": "Mercedes",
            "DriverId": "hamilton",
            "GridPosition": 1.0,
            "QualifyingPosition": 1.0,
            "FinalPosition": 2.0,
            "DNF": False,
            "Q_Best": 74.4,
            "HasSprint": 0,
            "SprintPosition_Cleaned": 0.0,
            "SprintPoints_Cleaned": 0.0,
            "StartedFromPitLane": 0,
            "Q2_Reached": 1,
            "Q3_Reached": 1,
            "Q_DeltaToPole": 0.0,
        }
    )
    rows.append(
        {
            "Season": 2021,
            "Round": 2,
            "EventName": "Imola GP",
            "CanonicalTeam": "Mercedes",
            "DriverId": "bottas",
            "GridPosition": 8.0,
            "QualifyingPosition": 8.0,
            "FinalPosition": 18.0,
            "DNF": True,
            "Q_Best": 75.2,
            "HasSprint": 0,
            "SprintPosition_Cleaned": 0.0,
            "SprintPoints_Cleaned": 0.0,
            "StartedFromPitLane": 0,
            "Q2_Reached": 1,
            "Q3_Reached": 1,
            "Q_DeltaToPole": 0.8,
        }
    )
    # Race 3
    rows.append(
        {
            "Season": 2021,
            "Round": 3,
            "EventName": "Portimao GP",
            "CanonicalTeam": "Mercedes",
            "DriverId": "hamilton",
            "GridPosition": 2.0,
            "QualifyingPosition": 2.0,
            "FinalPosition": 1.0,
            "DNF": False,
            "Q_Best": 78.5,
            "HasSprint": 0,
            "SprintPosition_Cleaned": 0.0,
            "SprintPoints_Cleaned": 0.0,
            "StartedFromPitLane": 0,
            "Q2_Reached": 1,
            "Q3_Reached": 1,
            "Q_DeltaToPole": 0.1,
        }
    )
    rows.append(
        {
            "Season": 2021,
            "Round": 3,
            "EventName": "Portimao GP",
            "CanonicalTeam": "Mercedes",
            "DriverId": "bottas",
            "GridPosition": 1.0,
            "QualifyingPosition": 1.0,
            "FinalPosition": 3.0,
            "DNF": False,
            "Q_Best": 78.4,
            "HasSprint": 0,
            "SprintPosition_Cleaned": 0.0,
            "SprintPoints_Cleaned": 0.0,
            "StartedFromPitLane": 0,
            "Q2_Reached": 1,
            "Q3_Reached": 1,
            "Q_DeltaToPole": 0.0,
        }
    )
    return pd.DataFrame(rows)


def test_add_global_event_id(sample_race_history_df):
    df_id = add_global_event_id(sample_race_history_df)
    assert "GlobalEventId" in df_id.columns
    assert sorted(df_id["GlobalEventId"].unique().tolist()) == [0, 1, 2]


def test_engineer_grid_and_qualifying_features(sample_race_history_df):
    df_id = add_global_event_id(sample_race_history_df)
    df_feat = engineer_grid_and_qualifying_features(df_id)

    assert "GridVsQualifying" in df_feat.columns
    assert "FrontRowStart" in df_feat.columns
    assert "Top5GridStart" in df_feat.columns
    assert "Top10GridStart" in df_feat.columns
    assert "QualifyingPaceRatio" in df_feat.columns

    # Test P1 pole ratio is 1.0
    r3_bottas = df_feat[
        (df_feat["DriverId"] == "bottas") & (df_feat["Round"] == 3)
    ].iloc[0]
    assert np.isclose(r3_bottas["QualifyingPaceRatio"], 1.0)
    assert r3_bottas["FrontRowStart"] == 1


def test_engineer_driver_historical_features_shift(sample_race_history_df):
    df_id = add_global_event_id(sample_race_history_df)
    df_driver = engineer_driver_historical_features(df_id)

    ham_r1 = df_driver[
        (df_driver["DriverId"] == "hamilton") & (df_driver["Round"] == 1)
    ].iloc[0]
    ham_r2 = df_driver[
        (df_driver["DriverId"] == "hamilton") & (df_driver["Round"] == 2)
    ].iloc[0]
    ham_r3 = df_driver[
        (df_driver["DriverId"] == "hamilton") & (df_driver["Round"] == 3)
    ].iloc[0]

    # In Race 1, Hamilton has 0 prior races
    assert ham_r1["DriverCareerRaces"] == 0
    assert ham_r1["DriverIsRookie"] == 1

    # In Race 2, Hamilton's prior race finish was 1.0 (from Race 1)
    assert ham_r2["DriverCareerRaces"] == 1
    assert np.isclose(ham_r2["DriverCareerAvgFinish"], 1.0)
    assert np.isclose(ham_r2["DriverRecentForm3"], 1.0)

    # In Race 3, Hamilton finished 2.0 in Race 2 -> Career Avg is (1.0 + 2.0) / 2 = 1.5
    assert ham_r3["DriverCareerRaces"] == 2
    assert np.isclose(ham_r3["DriverCareerAvgFinish"], 1.5)


def test_engineer_constructor_historical_features_shift(sample_race_history_df):
    df_id = add_global_event_id(sample_race_history_df)
    df_const = engineer_constructor_historical_features(df_id)

    r1_team = df_const[df_const["Round"] == 1].iloc[0]
    r2_team = df_const[df_const["Round"] == 2].iloc[0]

    # Race 1 constructor prior races = 0
    assert r1_team["ConstructorCareerRaces"] == 0

    # Race 1 Mercedes finishes: P1 and P3 -> Team mean finish = 2.0
    # In Race 2, constructor career avg finish should reflect Race 1's 2.0
    assert r2_team["ConstructorCareerRaces"] == 1
    assert np.isclose(r2_team["ConstructorCareerAvgFinish"], 2.0)


def test_engineer_teammate_relative_features(sample_race_history_df):
    df_id = add_global_event_id(sample_race_history_df)
    df_team = engineer_teammate_relative_features(df_id)

    # In Round 1, Hamilton was P2, Bottas was P3 -> Hamilton TeammateGridDelta is 2 - 3 = -1.0
    ham_r1 = df_team[
        (df_team["DriverId"] == "hamilton") & (df_team["Round"] == 1)
    ].iloc[0]
    bot_r1 = df_team[(df_team["DriverId"] == "bottas") & (df_team["Round"] == 1)].iloc[
        0
    ]

    assert np.isclose(ham_r1["TeammateGridDelta"], -1.0)
    assert np.isclose(bot_r1["TeammateGridDelta"], 1.0)


def test_build_all_engineered_features(sample_race_history_df):
    full_df = build_all_engineered_features(sample_race_history_df)

    assert full_df.shape[0] == sample_race_history_df.shape[0]
    assert "DriverRecentForm5" in full_df.columns
    assert "ConstructorRecentForm5" in full_df.columns
    assert "DriverCircuitAvgFinish" in full_df.columns
    assert "SeasonProgress" in full_df.columns
    assert "TeammateGridDelta" in full_df.columns
