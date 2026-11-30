"""
Unit tests for Future Race Prediction Engine (app/utils/future_predictor.py).
Verifies that upcoming and hypothetical race scenarios correctly construct all 46 required
pre-race features and generate valid, bounded finishing position predictions.
"""

import pandas as pd
import pytest

from app.utils.future_predictor import (
    build_future_race_input,
    predict_future_race,
)
from app.utils.model_loader import load_production_pipeline
from src.feature_selection import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
)


@pytest.fixture
def dummy_reference_df():
    """Create a minimal synthetic reference DataFrame with history."""
    return pd.DataFrame(
        [
            {
                "GlobalEventId": 10,
                "DriverId": "leclerc",
                "FullName": "Charles Leclerc",
                "Abbreviation": "LEC",
                "CanonicalTeam": "Ferrari",
                "TeamId": "ferrari",
                "DriverCareerAvgFinish": 7.35,
                "DriverRecentForm3": 6.0,
                "DriverRecentForm5": 6.5,
                "DriverConsistency5": 4.2,
                "DriverCareerPodiumRate": 0.30,
                "DriverCareerTop10Rate": 0.80,
                "DriverCareerDNFRate": 0.14,
                "DriverCareerAvgGrid": 5.5,
                "DriverCareerRaces": 150.0,
                "DriverIsRookie": 0,
                "DriverSeasonsActive": 6,
                "ConstructorCareerAvgFinish": 6.8,
                "ConstructorRecentForm5": 7.0,
                "ConstructorRecentForm10": 7.2,
                "ConstructorConsistency5": 4.0,
                "ConstructorCareerWinRate": 0.12,
                "ConstructorCareerPodiumRate": 0.35,
                "ConstructorCareerTop10Rate": 0.82,
                "ConstructorCareerDNFRate": 0.18,
                "ConstructorCareerAvgGrid": 5.8,
            }
        ]
    )


def test_build_future_race_input_schema(dummy_reference_df):
    """Verify built input DataFrame contains all 46 features expected by model."""
    df_input = build_future_race_input(
        driver_id="leclerc",
        constructor="Ferrari",
        grid_position=4.0,
        qualifying_position=4.0,
        event_name="Monaco Grand Prix",
        reference_df=dummy_reference_df,
    )

    req_cols = SELECTED_NUMERICAL_FEATURES + SELECTED_CATEGORICAL_FEATURES + ["Season"]
    for col in req_cols:
        assert col in df_input.columns, f"Missing required column: {col}"

    assert df_input["GridPosition"].iloc[0] == 4.0
    assert df_input["QualifyingPosition"].iloc[0] == 4.0
    assert df_input["Top5GridStart"].iloc[0] == 1
    assert df_input["FrontRowStart"].iloc[0] == 0
    assert df_input["CanonicalTeam"].iloc[0] == "Ferrari"
    assert df_input["DriverId"].iloc[0] == "leclerc"


def test_predict_future_race_execution(dummy_reference_df):
    """Verify end-to-end future race inference with the production pipeline."""
    pipeline, _ = load_production_pipeline()
    df_input = build_future_race_input(
        driver_id="leclerc",
        constructor="Ferrari",
        grid_position=4.0,
        qualifying_position=4.0,
        event_name="Monaco Grand Prix",
        reference_df=dummy_reference_df,
    )

    result = predict_future_race(pipeline, df_input)

    assert "PredictedPosition" in result
    assert 1.0 <= result["PredictedPosition"] <= 20.0
    assert isinstance(result["RoundedPosition"], int)
    assert 1 <= result["RoundedPosition"] <= 20
    assert "ExpectedStatus" in result
    assert "CI_80" in result
    assert "CI_90" in result
    assert 0.0 <= result["PodiumProbability"] <= 100.0
    assert 0.0 <= result["PointsProbability"] <= 100.0
    assert 0.0 <= result["DNFRiskPercent"] <= 100.0
