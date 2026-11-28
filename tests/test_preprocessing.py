"""
Unit tests for data preprocessing module (src/preprocessing.py).
"""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    chronological_split,
    clean_raw_data,
    create_data_dictionary,
    get_preprocessor_pipeline,
)


@pytest.fixture
def mock_raw_df():
    data = [
        # Normal finisher 2021
        {
            "Season": 2021,
            "Year": 2021,
            "Round": 1,
            "RoundNumber": 1,
            "EventName": "Bahrain Grand Prix",
            "EventFormat": "conventional",
            "DriverNumber": 44,
            "Abbreviation": "HAM",
            "FullName": "Lewis Hamilton",
            "TeamName": "Mercedes",
            "Position": 1.0,
            "FinalPosition": 1.0,
            "GridPosition": 2.0,
            "ClassifiedPosition": "1",
            "Status": "Finished",
            "Points": 25.0,
            "Time": "1:32:03.897",
            "Time_seconds": 5523.897,
            "DriverId": "hamilton",
            "TeamId": "mercedes",
            "DNF": False,
            "QualifyingPosition": 2.0,
            "Q1": 90.5,
            "Q2": 90.0,
            "Q3": 89.5,
            "SprintPosition": np.nan,
            "SprintPoints": np.nan,
            "SprintStatus": np.nan,
            "SprintGridPosition": np.nan,
        },
        # Pole sitter 2021
        {
            "Season": 2021,
            "Year": 2021,
            "Round": 1,
            "RoundNumber": 1,
            "EventName": "Bahrain Grand Prix",
            "EventFormat": "conventional",
            "DriverNumber": 33,
            "Abbreviation": "VER",
            "FullName": "Max Verstappen",
            "TeamName": "Red Bull Racing",
            "Position": 2.0,
            "FinalPosition": 2.0,
            "GridPosition": 1.0,
            "ClassifiedPosition": "2",
            "Status": "Finished",
            "Points": 18.0,
            "Time": "+0.745",
            "Time_seconds": 5524.642,
            "DriverId": "max_verstappen",
            "TeamId": "red_bull",
            "DNF": False,
            "QualifyingPosition": 1.0,
            "Q1": 90.4,
            "Q2": 89.8,
            "Q3": 89.0,
            "SprintPosition": np.nan,
            "SprintPoints": np.nan,
            "SprintStatus": np.nan,
            "SprintGridPosition": np.nan,
        },
        # Pit-lane starter with missing QualifyingPosition
        {
            "Season": 2021,
            "Year": 2021,
            "Round": 1,
            "RoundNumber": 1,
            "EventName": "Bahrain Grand Prix",
            "EventFormat": "conventional",
            "DriverNumber": 11,
            "Abbreviation": "PER",
            "FullName": "Sergio Perez",
            "TeamName": "Red Bull Racing",
            "Position": 5.0,
            "FinalPosition": 5.0,
            "GridPosition": 0.0,
            "ClassifiedPosition": "5",
            "Status": "Finished",
            "Points": 10.0,
            "Time": "+52.047",
            "Time_seconds": 5575.944,
            "DriverId": "perez",
            "TeamId": "red_bull",
            "DNF": False,
            "QualifyingPosition": np.nan,
            "Q1": np.nan,
            "Q2": np.nan,
            "Q3": np.nan,
            "SprintPosition": np.nan,
            "SprintPoints": np.nan,
            "SprintStatus": np.nan,
            "SprintGridPosition": np.nan,
        },
        # Non-starter (DNS)
        {
            "Season": 2021,
            "Year": 2021,
            "Round": 22,
            "RoundNumber": 22,
            "EventName": "Abu Dhabi Grand Prix",
            "EventFormat": "conventional",
            "DriverNumber": 9,
            "Abbreviation": "MAZ",
            "FullName": "Nikita Mazepin",
            "TeamName": "Haas F1 Team",
            "Position": np.nan,
            "FinalPosition": np.nan,
            "GridPosition": np.nan,
            "ClassifiedPosition": "19",
            "Status": "Did not start",
            "Points": 0.0,
            "Time": np.nan,
            "Time_seconds": np.nan,
            "DriverId": "mazepin",
            "TeamId": "haas",
            "DNF": True,
            "QualifyingPosition": 20.0,
            "Q1": 95.0,
            "Q2": np.nan,
            "Q3": np.nan,
            "SprintPosition": np.nan,
            "SprintPoints": np.nan,
            "SprintStatus": np.nan,
            "SprintGridPosition": np.nan,
        },
        # 2024 validation record
        {
            "Season": 2024,
            "Year": 2024,
            "Round": 1,
            "RoundNumber": 1,
            "EventName": "Bahrain Grand Prix",
            "EventFormat": "conventional",
            "DriverNumber": 1,
            "Abbreviation": "VER",
            "FullName": "Max Verstappen",
            "TeamName": "Red Bull Racing",
            "Position": 1.0,
            "FinalPosition": 1.0,
            "GridPosition": 1.0,
            "ClassifiedPosition": "1",
            "Status": "Finished",
            "Points": 26.0,
            "Time": "1:31:44.742",
            "Time_seconds": 5504.742,
            "DriverId": "max_verstappen",
            "TeamId": "red_bull",
            "DNF": False,
            "QualifyingPosition": 1.0,
            "Q1": 89.0,
            "Q2": 88.5,
            "Q3": 88.0,
            "SprintPosition": np.nan,
            "SprintPoints": np.nan,
            "SprintStatus": np.nan,
            "SprintGridPosition": np.nan,
        },
        # 2025 test record (with sprint)
        {
            "Season": 2025,
            "Year": 2025,
            "Round": 2,
            "RoundNumber": 2,
            "EventName": "Chinese Grand Prix",
            "EventFormat": "sprint",
            "DriverNumber": 4,
            "Abbreviation": "NOR",
            "FullName": "Lando Norris",
            "TeamName": "McLaren",
            "Position": 1.0,
            "FinalPosition": 1.0,
            "GridPosition": 1.0,
            "ClassifiedPosition": "1",
            "Status": "Finished",
            "Points": 25.0,
            "Time": "1:35:00.000",
            "Time_seconds": 5700.000,
            "DriverId": "norris",
            "TeamId": "mclaren",
            "DNF": False,
            "QualifyingPosition": 1.0,
            "Q1": 92.0,
            "Q2": 91.5,
            "Q3": 90.8,
            "SprintPosition": 1.0,
            "SprintPoints": 8.0,
            "SprintStatus": "Finished",
            "SprintGridPosition": 1.0,
        },
    ]
    return pd.DataFrame(data)


def test_clean_raw_data(mock_raw_df):
    cleaned = clean_raw_data(mock_raw_df)

    assert len(cleaned) == len(mock_raw_df)
    assert "IsTargetAvailable" in cleaned.columns
    assert "CanonicalTeam" in cleaned.columns
    assert "StartedFromPitLane" in cleaned.columns
    assert "Q_DeltaToPole" in cleaned.columns

    # Non-starter target check
    mazepin_row = cleaned[cleaned["DriverId"] == "mazepin"].iloc[0]
    assert mazepin_row["IsTargetAvailable"] == False

    # Pit lane starter check
    perez_row = cleaned[cleaned["DriverId"] == "perez"].iloc[0]
    assert perez_row["StartedFromPitLane"] == 1
    assert perez_row["GridPosition"] == 20.0
    assert perez_row["QualifyingPosition_Imputed"] == 1
    assert perez_row["QualifyingPosition"] == 20.0

    # Delta to pole check (VER had pole time 89.0, HAM best 89.5 -> delta 0.5)
    ver_row = cleaned[
        (cleaned["DriverId"] == "max_verstappen") & (cleaned["Season"] == 2021)
    ].iloc[0]
    ham_row = cleaned[cleaned["DriverId"] == "hamilton"].iloc[0]
    assert np.isclose(ver_row["Q_DeltaToPole"], 0.0)
    assert np.isclose(ham_row["Q_DeltaToPole"], 0.5)

    # Sprint feature check
    norris_row = cleaned[cleaned["DriverId"] == "norris"].iloc[0]
    assert norris_row["HasSprint"] == 1
    assert norris_row["SprintPosition_Cleaned"] == 1.0
    assert norris_row["SprintPoints_Cleaned"] == 8.0


def test_chronological_split(mock_raw_df):
    cleaned = clean_raw_data(mock_raw_df)
    train_df, val_df, test_df = chronological_split(cleaned)

    assert all(train_df["Season"].between(2018, 2023))
    assert all(val_df["Season"] == 2024)
    assert all(test_df["Season"] == 2025)

    # Check non-overlap
    train_seasons = set(train_df["Season"])
    val_seasons = set(val_df["Season"])
    test_seasons = set(test_df["Season"])

    assert len(train_seasons.intersection(val_seasons)) == 0
    assert len(train_seasons.intersection(test_seasons)) == 0
    assert len(val_seasons.intersection(test_seasons)) == 0


def test_get_preprocessor_pipeline(mock_raw_df):
    cleaned = clean_raw_data(mock_raw_df)
    train_df, val_df, test_df = chronological_split(cleaned)

    # Filter out non-target records for training
    train_valid = train_df[train_df["IsTargetAvailable"] == True]

    pipeline = get_preprocessor_pipeline()
    pipeline.fit(train_valid)

    # Transform splits
    X_train = pipeline.transform(train_valid)
    X_val = pipeline.transform(val_df)
    X_test = pipeline.transform(test_df)

    assert X_train.shape[0] == len(train_valid)
    assert X_val.shape[0] == len(val_df)
    assert X_test.shape[0] == len(test_df)

    assert not np.isnan(X_train).any()
    assert not np.isnan(X_val).any()
    assert not np.isnan(X_test).any()


def test_preprocessor_pipeline_rejects_leakage():
    with pytest.raises(ValueError, match="Data leakage detected"):
        get_preprocessor_pipeline(numerical_features=["GridPosition", "FinalPosition"])


def test_create_data_dictionary():
    dict_df = create_data_dictionary()
    assert len(dict_df) > 20
    assert {"ColumnName", "DataType", "Category", "Description", "ModelUsage"}.issubset(dict_df.columns)
    assert "FinalPosition" in dict_df["ColumnName"].values
    assert "GridPosition" in dict_df["ColumnName"].values
