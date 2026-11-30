"""
Unit and integration tests for Phase 8 Streamlit dashboard utilities,
prediction engine, data loaders, and chart components.
"""

import pandas as pd
import plotly.graph_objects as go

from app.components.charts import (
    plot_actual_vs_predicted,
    plot_error_by_grid_tier,
    plot_grid_vs_predicted,
    plot_residual_distribution,
)
from app.utils.data_loader import (
    load_engineered_features,
    load_explainability_data,
    load_final_test_metrics,
    load_final_test_predictions,
    load_historical_data,
)
from app.utils.model_loader import load_production_pipeline
from app.utils.prediction_engine import (
    generate_event_predictions,
    get_required_feature_columns,
)
from src.feature_selection import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
)


def test_production_model_loads():
    """Verify production model pipeline loads and contains required steps."""
    pipeline, _meta = load_production_pipeline()
    assert pipeline is not None
    assert "preprocessor" in pipeline.named_steps
    assert "regressor" in pipeline.named_steps


def test_required_feature_columns_contract():
    """Verify prediction engine requires exactly the frozen feature set."""
    req_cols = get_required_feature_columns()
    expected = set(
        SELECTED_NUMERICAL_FEATURES + SELECTED_CATEGORICAL_FEATURES + ["Season"]
    )
    assert set(req_cols) == expected


def test_data_loader_dataframes():
    """Verify all data loading utilities return non-empty DataFrames."""
    df_hist = load_historical_data()
    assert isinstance(df_hist, pd.DataFrame)
    assert len(df_hist) > 0

    df_eng = load_engineered_features()
    assert isinstance(df_eng, pd.DataFrame)
    assert len(df_eng) > 0

    df_preds = load_final_test_predictions()
    assert isinstance(df_preds, pd.DataFrame)
    assert len(df_preds) > 0

    df_metrics = load_final_test_metrics()
    assert isinstance(df_metrics, pd.DataFrame)
    assert len(df_metrics) > 0

    exp = load_explainability_data()
    assert "permutation" in exp
    assert "coefficients" in exp


def test_prediction_engine_on_sample_event():
    """Verify prediction engine executes end-to-end inference on a single race event."""
    pipeline, _ = load_production_pipeline()
    df_eng = load_engineered_features()

    # Pick the first 2025 event
    sample_event = df_eng[df_eng["Season"] == 2025].sort_values(by="Round").head(20)
    assert len(sample_event) > 0

    preds_df = generate_event_predictions(pipeline, sample_event)

    assert isinstance(preds_df, pd.DataFrame)
    assert len(preds_df) == len(sample_event)
    assert "Driver" in preds_df.columns
    assert "Constructor" in preds_df.columns
    assert "GridPosition" in preds_df.columns
    assert "PredictedPosition" in preds_df.columns
    assert "RoundedPosition" in preds_df.columns

    # Verify physical bounds [1.0, 20.0]
    assert (preds_df["PredictedPosition"] >= 1.0).all()
    assert (preds_df["PredictedPosition"] <= 20.0).all()
    assert (preds_df["RoundedPosition"] >= 1).all()
    assert (preds_df["RoundedPosition"] <= 20).all()


def test_chart_component_generation():
    """Verify all Plotly chart builders return valid Figure objects without crashing."""
    df_preds = load_final_test_predictions()

    fig_actual = plot_actual_vs_predicted(df_preds)
    assert isinstance(fig_actual, go.Figure)

    fig_resid = plot_residual_distribution(df_preds)
    assert isinstance(fig_resid, go.Figure)

    fig_tier = plot_error_by_grid_tier(df_preds)
    assert isinstance(fig_tier, go.Figure)

    sample_race = df_preds.head(20).rename(
        columns={"FullName": "Driver", "CanonicalTeam": "Constructor"}
    )
    fig_slope = plot_grid_vs_predicted(sample_race)
    assert isinstance(fig_slope, go.Figure)
