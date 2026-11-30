"""
Plotly chart components for Streamlit dashboard.
Provides clean, dark-themed, motorsport-inspired interactive visualizations.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

DARK_LAYOUT = {
    "paper_bgcolor": "#0e1117",
    "plot_bgcolor": "#161b26",
    "font": {"color": "#ffffff", "family": "Arial, sans-serif"},
    "margin": {"l": 40, "r": 40, "t": 50, "b": 40},
}


def plot_grid_vs_predicted(df_race_preds: pd.DataFrame) -> go.Figure:
    """Create slope/dumbbell comparison between Starting Grid and Predicted Finish."""
    fig = go.Figure()

    # Sort by GridPosition
    df_sorted = df_race_preds.sort_values(by="GridPosition").reset_index(drop=True)

    # Add connecting lines
    for _, row in df_sorted.iterrows():
        gain = row["GridPosition"] - row["PredictedPosition"]
        line_color = (
            "#2ecc71" if gain > 0.5 else ("#e74c3c" if gain < -0.5 else "#7f8c8d")
        )
        fig.add_trace(
            go.Scatter(
                x=["Starting Grid", "Predicted Finish"],
                y=[row["GridPosition"], row["PredictedPosition"]],
                mode="lines+markers",
                line={"color": line_color, "width": 2.5},
                marker={"size": 8, "color": line_color},
                hoverinfo="text",
                hovertext=f"<b>{row['Driver']}</b> ({row['Constructor']})<br>Grid: P{row['GridPosition']:.0f} → Pred: P{row['PredictedPosition']:.2f}<br>Net Delta: {gain:+.2f} spots",
                showlegend=False,
            )
        )

    fig.update_layout(
        **DARK_LAYOUT,
        title="<b>Starting Grid vs. Predicted Finishing Position</b>",
        yaxis={
            "title": "Position Rank",
            "autorange": "reversed",
            "dtick": 2,
            "gridcolor": "#2d3748",
            "zerolinecolor": "#4a5568",
        },
        xaxis={"gridcolor": "#2d3748"},
        height=520,
    )
    return fig


def plot_actual_vs_predicted(df_preds: pd.DataFrame) -> go.Figure:
    """Scatter plot comparing predicted vs actual finishing position."""
    fig = px.scatter(
        df_preds,
        x="PredictedPosition",
        y="FinalPosition",
        color="Status",
        hover_data=["FullName", "EventName", "GridPosition", "AbsError"],
        color_discrete_map={
            "Finished": "#2ecc71",
            "Lapped": "#3498db",
            "+1 Lap": "#3498db",
            "+2 Laps": "#3498db",
            "Retired": "#e74c3c",
            "Disqualified": "#9b59b6",
            "Collision": "#e67e22",
        },
    )

    # 1:1 perfect line
    fig.add_trace(
        go.Scatter(
            x=[1, 20],
            y=[1, 20],
            mode="lines",
            line={"color": "#ffffff", "dash": "dash", "width": 2},
            name="Ideal 1:1 Reference",
        )
    )

    fig.update_layout(
        **DARK_LAYOUT,
        title="<b>Actual vs. Predicted Finishing Position (2025 Test Set)</b>",
        xaxis={
            "title": "Predicted Position", "range": [0.5, 20.5], "dtick": 2, "gridcolor": "#2d3748"
        },
        yaxis={
            "title": "Actual Classified Finish",
            "range": [0.5, 20.5],
            "dtick": 2,
            "gridcolor": "#2d3748",
        },
        height=500,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    return fig


def plot_residual_distribution(df_preds: pd.DataFrame) -> go.Figure:
    """Histogram of prediction residuals (Actual - Predicted)."""
    fig = px.histogram(
        df_preds,
        x="PredictionError",
        nbins=30,
        color_discrete_sequence=["#e10600"],
        marginal="box",
    )
    fig.add_vline(
        x=0, line_dash="dash", line_color="#ffffff", annotation_text="Zero Residual"
    )

    fig.update_layout(
        **DARK_LAYOUT,
        title="<b>Prediction Residual Distribution (Actual - Predicted)</b>",
        xaxis={"title": "Residual Error (Positions)", "gridcolor": "#2d3748"},
        yaxis={"title": "Driver Count", "gridcolor": "#2d3748"},
        height=450,
    )
    return fig


def plot_error_by_grid_tier(df_preds: pd.DataFrame) -> go.Figure:
    """Bar chart showing MAE broken down by starting grid tier."""
    df_plot = df_preds.copy()
    df_plot["GridTier"] = pd.cut(
        df_plot["GridPosition"],
        bins=[0, 3, 6, 10, 15, 21],
        labels=[
            "P1–P3 (Front Row)",
            "P4–P6 (Upper Grid)",
            "P7–P10 (Points)",
            "P11–P15 (Midfield)",
            "P16–P20 (Backmarkers)",
        ],
    )
    summary = (
        df_plot.groupby("GridTier", observed=True)["AbsError"].mean().reset_index()
    )

    fig = px.bar(
        summary,
        x="GridTier",
        y="AbsError",
        color="AbsError",
        color_continuous_scale="Reds",
        text_auto=".2f",
    )
    fig.update_layout(
        **DARK_LAYOUT,
        title="<b>Mean Absolute Error by Starting Grid Tier (2025 Test Set)</b>",
        xaxis={"title": "Starting Grid Tier", "gridcolor": "#2d3748"},
        yaxis={"title": "Mean Absolute Error (Positions)", "gridcolor": "#2d3748"},
        coloraxis_showscale=False,
        height=420,
    )
    return fig


def plot_feature_importance_bar(
    df_importance: pd.DataFrame, top_n: int = 10
) -> go.Figure:
    """Horizontal bar chart for feature importances."""
    df_top = df_importance.head(top_n).sort_values(by="Importance_Mean", ascending=True)

    fig = go.Figure(
        go.Bar(
            x=df_top["Importance_Mean"],
            y=df_top["Feature"],
            orientation="h",
            marker={"color": "#e10600"},
            text=[f"{v:.3f}" for v in df_top["Importance_Mean"]],
            textposition="outside",
        )
    )

    fig.update_layout(
        **DARK_LAYOUT,
        title=f"<b>Top {top_n} Features by Permutation Importance</b>",
        xaxis={"title": "MAE Degradation When Feature Shuffled", "gridcolor": "#2d3748"},
        yaxis={"gridcolor": "#2d3748"},
        height=450,
    )
    return fig
