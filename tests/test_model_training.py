"""
Unit tests for Phase 6 model training, evaluation, and time-aware cross-validation.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.feature_selection import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
)
from src.model_evaluation import (
    compute_regression_metrics,
    evaluate_cross_validation,
)
from src.model_training import (
    F1SeasonTimeSeriesSplit,
    get_model_pipeline,
)


@pytest.fixture
def mock_f1_dataset():
    """Create a minimal synthetic F1 dataset spanning 2018-2020."""
    np.random.seed(42)
    rows = []
    for season in [2018, 2019, 2020]:
        for rnd in [1, 2]:
            for pos in range(1, 21):
                rows.append(
                    {
                        "Season": season,
                        "Round": rnd,
                        "DriverId": f"driver_{pos}",
                        "TeamId": f"team_{pos % 10}",
                        "CanonicalTeam": f"canonical_{pos % 10}",
                        "EventName": f"event_{rnd}",
                        "GridPosition": float(pos),
                        "QualifyingPosition": float(pos),
                        "FinalPosition": float(pos + np.random.choice([-1, 0, 1])),
                        "IsTargetAvailable": True,
                        # Selected numeric features (fill with mock values)
                        "GridVsQualifying": 0.0,
                        "QualifyingPaceRatio": 1.01,
                        "Q_DeltaToPole": 0.5,
                        "StartedFromPitLane": 0,
                        "FrontRowStart": 1 if pos <= 2 else 0,
                        "Top5GridStart": 1 if pos <= 5 else 0,
                        "Top10GridStart": 1 if pos <= 10 else 0,
                        "Q2_Reached": 1 if pos <= 15 else 0,
                        "Q3_Reached": 1 if pos <= 10 else 0,
                        "DriverCareerAvgFinish": float(pos),
                        "DriverRecentForm3": float(pos),
                        "DriverRecentForm5": float(pos),
                        "DriverConsistency5": 2.0,
                        "DriverCareerPodiumRate": 0.1,
                        "DriverCareerTop10Rate": 0.5,
                        "DriverCareerDNFRate": 0.1,
                        "DriverCareerAvgGrid": float(pos),
                        "DriverCareerRaces": 20.0,
                        "DriverIsRookie": 0,
                        "ConstructorCareerAvgFinish": float(pos),
                        "ConstructorRecentForm5": float(pos),
                        "ConstructorRecentForm10": float(pos),
                        "ConstructorConsistency5": 2.0,
                        "ConstructorCareerWinRate": 0.05,
                        "ConstructorCareerPodiumRate": 0.1,
                        "ConstructorCareerTop10Rate": 0.5,
                        "ConstructorCareerDNFRate": 0.1,
                        "ConstructorCareerAvgGrid": float(pos),
                        "DriverCircuitAvgFinish": float(pos),
                        "DriverHasCircuitExperience": 1,
                        "ConstructorCircuitAvgFinish": float(pos),
                        "TeammateGridDelta": 0.0,
                        "SeasonProgress": 0.5,
                        "RacesBeforeEvent": rnd - 1,
                        "SeasonPhase_Early": 1,
                        "SeasonPhase_Late": 0,
                        "DriverSeasonsActive": 3,
                        "HasSprint": 0,
                        "SprintPosition_Cleaned": 0.0,
                        "SprintPoints_Cleaned": 0.0,
                    }
                )
    return pd.DataFrame(rows)


def test_time_series_split_chronological(mock_f1_dataset):
    """Verify that expanding-window splits respect chronological season ordering."""
    cv = F1SeasonTimeSeriesSplit(season_col="Season", min_train_seasons=1)
    splits = list(cv.split(mock_f1_dataset))

    # 3 seasons (2018, 2019, 2020) with min_train_seasons=1 yields 2 splits
    assert len(splits) == 2

    # Fold 1: train 2018, val 2019
    tr_1, va_1 = splits[0]
    assert set(mock_f1_dataset.iloc[tr_1]["Season"].unique()) == {2018}
    assert set(mock_f1_dataset.iloc[va_1]["Season"].unique()) == {2019}

    # Fold 2: train 2018-2019, val 2020
    tr_2, va_2 = splits[1]
    assert set(mock_f1_dataset.iloc[tr_2]["Season"].unique()) == {2018, 2019}
    assert set(mock_f1_dataset.iloc[va_2]["Season"].unique()) == {2020}


def test_regression_metrics_calculation():
    """Verify calculation of MAE, RMSE, R2, MedAE and tolerance accuracy."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.0, 3.0, 2.0, 6.0, 5.0])

    metrics = compute_regression_metrics(y_true, y_pred)
    assert "MAE" in metrics
    assert "RMSE" in metrics
    assert "R2" in metrics
    assert "MedAE" in metrics
    assert "Within_1_Acc" in metrics
    assert "Within_3_Acc" in metrics
    assert metrics["MAE"] == 0.8  # |0 + 1 + 1 + 2 + 0| / 5 = 4/5 = 0.8
    assert metrics["MedAE"] == 1.0


def test_pipeline_factory_instantiation():
    """Verify that get_model_pipeline creates valid scikit-learn Pipelines."""
    for model_name in [
        "DummyMean",
        "Ridge",
        "RandomForest",
        "HistGradientBoosting",
        "LightGBM",
        "XGBoost",
    ]:
        pipeline = get_model_pipeline(model_name)
        assert isinstance(pipeline, Pipeline)
        assert "preprocessor" in pipeline.named_steps
        assert "regressor" in pipeline.named_steps


def test_cross_validation_execution(mock_f1_dataset):
    """Verify that expanding-window cross validation executes cleanly."""
    features = SELECTED_NUMERICAL_FEATURES + SELECTED_CATEGORICAL_FEATURES
    df_folds, summary = evaluate_cross_validation(
        pipeline_factory=lambda: get_model_pipeline("Ridge"),
        df_train=mock_f1_dataset,
        feature_cols=features,
        target_col="FinalPosition",
        season_col="Season",
    )
    assert len(df_folds) == 2
    assert "CV_MAE_Mean" in summary
    assert summary["CV_MAE_Mean"] > 0.0
