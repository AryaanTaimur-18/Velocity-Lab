"""
F1 Racing Analytics & Prediction System - Race Prediction Page
Interactive pre-race prediction engine utilizing the finalized production pipeline.
Supports both upcoming/custom race scenarios and full historical Grand Prix replay grids.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.components.charts import plot_grid_vs_predicted
from app.utils.data_loader import load_engineered_features
from app.utils.formatting import inject_custom_css
from app.utils.future_predictor import (
    build_future_race_input,
    get_latest_constructor_profiles,
    get_latest_driver_profiles,
    predict_future_race,
)
from app.utils.model_loader import load_production_pipeline
from app.utils.prediction_engine import generate_event_predictions

st.set_page_config(page_title="Race Predictions — F1", page_icon="🔮", layout="wide")
inject_custom_css()

st.title("🔮 Pre-Race Finishing Position Prediction")
st.markdown("""
Generate machine learning predictions using the finalized **Ridge Production Pipeline** (`models/final_model/final_pipeline.pkl`).
All inputs represent **strictly pre-race information** established before race start.
""")

# Load Model Pipeline
try:
    pipeline, metadata = load_production_pipeline()
    st.sidebar.success(
        f"Production Model Loaded: **{metadata.get('model_name', 'Ridge Regression')}**"
    )
except (FileNotFoundError, KeyError, ValueError, RuntimeError) as e:
    st.error(f"Failed to load production model: {e}")
    st.stop()

# Load pre-race feature repository
df_all_features = load_engineered_features()

# Tabbed Interface: Upcoming / Custom Race vs Historical Event Replay
tab_upcoming, tab_historical = st.tabs(
    ["🔮 Predict Upcoming / Custom Race", "🏁 Full Grand Prix Grid Replay"]
)

# ==============================================================================
# TAB 1: UPCOMING / CUSTOM RACE PREDICTOR
# ==============================================================================
with tab_upcoming:
    st.subheader("🏎️ Upcoming Grand Prix Pre-Race Simulator")
    st.markdown("""
    Configure driver details, constructor machinery, starting grid position, and historical performance metrics.
    The system populates verified historical telemetry baselines and runs inference through the production pipeline.
    """)

    # Extract available drivers and constructors
    driver_profiles = get_latest_driver_profiles(df_all_features)
    team_profiles = get_latest_constructor_profiles(df_all_features)

    driver_name_map = {
        prof.get("FullName", d_id.replace("_", " ").title()): d_id
        for d_id, prof in driver_profiles.items()
    }
    sorted_driver_names = sorted(driver_name_map.keys())
    default_driver_idx = (
        sorted_driver_names.index("Charles Leclerc")
        if "Charles Leclerc" in sorted_driver_names
        else 0
    )

    available_constructors = sorted(team_profiles.keys())
    default_team_idx = (
        available_constructors.index("Ferrari")
        if "Ferrari" in available_constructors
        else 0
    )

    available_events = sorted(df_all_features["EventName"].unique())
    default_event_idx = (
        available_events.index("Monaco Grand Prix")
        if "Monaco Grand Prix" in available_events
        else 0
    )

    col_u1, col_u2, col_u3 = st.columns(3)
    with col_u1:
        selected_driver_name = st.selectbox(
            "Driver", sorted_driver_names, index=default_driver_idx
        )
        selected_driver_id = driver_name_map[selected_driver_name]

    with col_u2:
        d_known_team = driver_profiles.get(selected_driver_id, {}).get(
            "CanonicalTeam", "Ferrari"
        )
        t_idx = (
            available_constructors.index(d_known_team)
            if d_known_team in available_constructors
            else default_team_idx
        )
        selected_constructor = st.selectbox(
            "Constructor", available_constructors, index=t_idx
        )

    with col_u3:
        selected_event_name = st.selectbox(
            "Grand Prix Event", available_events, index=default_event_idx
        )

    col_g1, col_g2, col_g3 = st.columns(3)
    with col_g1:
        grid_pos = st.number_input(
            "Starting Grid Position", min_value=1, max_value=20, value=4, step=1
        )
    with col_g2:
        qual_pos = st.number_input(
            "Qualifying Position", min_value=1, max_value=20, value=4, step=1
        )
    with col_g3:
        teammate_delta = st.slider(
            "Teammate Grid Delta",
            min_value=-15.0,
            max_value=15.0,
            value=0.0,
            step=1.0,
            help="Negative = Qualified ahead of teammate (e.g. -3 means 3 places ahead of teammate).",
        )

    # Historical Telemetry Overrides Accordion
    with st.expander(
        "📊 Historical Performance Signals & Engineered Pre-Race Overrides",
        expanded=False,
    ):
        st.caption(
            "Baseline metrics are automatically pulled from the latest shift-1 2018–2025 telemetry. You can adjust them for what-if scenarios."
        )

        d_prof = driver_profiles.get(selected_driver_id, {})
        t_prof = team_profiles.get(selected_constructor, {})

        ov_col1, ov_col2 = st.columns(2)
        with ov_col1:
            st.markdown("**Driver Historical Form (Shift-1)**")
            driver_career_avg = st.number_input(
                "Driver Career Avg Finish",
                min_value=1.0,
                max_value=20.0,
                value=float(d_prof.get("DriverCareerAvgFinish", 8.0)),
                step=0.1,
            )
            driver_form_5 = st.number_input(
                "Driver Recent Form (Last 5 GPs)",
                min_value=1.0,
                max_value=20.0,
                value=float(d_prof.get("DriverRecentForm5", 7.5)),
                step=0.1,
            )
            driver_podium_rate = st.slider(
                "Driver Career Podium Rate",
                min_value=0.0,
                max_value=1.0,
                value=float(d_prof.get("DriverCareerPodiumRate", 0.25)),
                step=0.05,
            )
            driver_dnf_rate = st.slider(
                "Driver Historical DNF Rate",
                min_value=0.0,
                max_value=0.50,
                value=float(d_prof.get("DriverCareerDNFRate", 0.14)),
                step=0.02,
            )

        with ov_col2:
            st.markdown(f"**{selected_constructor} Historical Form (Shift-1)**")
            team_career_avg = st.number_input(
                "Constructor Career Avg Finish",
                min_value=1.0,
                max_value=20.0,
                value=float(t_prof.get("ConstructorCareerAvgFinish", 7.5)),
                step=0.1,
            )
            team_form_10 = st.number_input(
                "Constructor Recent Form (Last 10 GPs)",
                min_value=1.0,
                max_value=20.0,
                value=float(t_prof.get("ConstructorRecentForm10", 7.5)),
                step=0.1,
            )
            team_win_rate = st.slider(
                "Constructor Career Win Rate",
                min_value=0.0,
                max_value=1.0,
                value=float(t_prof.get("ConstructorCareerWinRate", 0.10)),
                step=0.05,
            )
            q_delta_override = st.number_input(
                "Qualifying Delta to Pole (seconds)",
                min_value=0.0,
                max_value=5.0,
                value=0.15 * max(0, qual_pos - 1),
                step=0.05,
            )

    # Action Button
    sim_btn = st.button(
        "🚀 Predict Finishing Position & Status",
        type="primary",
        use_container_width=True,
    )

    if sim_btn or "last_sim_result" in st.session_state:
        if sim_btn:
            driver_overrides = {
                "DriverCareerAvgFinish": driver_career_avg,
                "DriverRecentForm3": driver_form_5,
                "DriverRecentForm5": driver_form_5,
                "DriverCareerPodiumRate": driver_podium_rate,
                "DriverCareerDNFRate": driver_dnf_rate,
                "FullName": selected_driver_name,
            }
            team_overrides = {
                "ConstructorCareerAvgFinish": team_career_avg,
                "ConstructorRecentForm5": team_form_10,
                "ConstructorRecentForm10": team_form_10,
                "ConstructorCareerWinRate": team_win_rate,
            }
            extra_overrides = {
                "TeammateGridDelta": float(teammate_delta),
                "Q_DeltaToPole": float(q_delta_override),
                "QualifyingPaceRatio": 1.0 + (q_delta_override / 80.0),
            }

            df_custom_input = build_future_race_input(
                driver_id=selected_driver_id,
                constructor=selected_constructor,
                grid_position=float(grid_pos),
                qualifying_position=float(qual_pos),
                event_name=selected_event_name,
                driver_history_override=driver_overrides,
                constructor_history_override=team_overrides,
                additional_features_override=extra_overrides,
                reference_df=df_all_features,
            )

            res = predict_future_race(pipeline, df_custom_input)
            st.session_state["last_sim_result"] = res
            st.session_state["last_sim_input"] = df_custom_input

        res = st.session_state["last_sim_result"]
        sim_input = st.session_state["last_sim_input"]

        st.divider()
        st.subheader("🏁 Pre-Race Prediction Outcome")

        # Metric Cards
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        with m_col1:
            st.metric(
                "Predicted Finishing Position",
                f"P{res['PredictedPosition']:.2f}",
                delta=f"{res['NetDelta']:+.2f} spots vs Grid",
                delta_color="normal" if res["NetDelta"] >= 0 else "inverse",
            )
        with m_col2:
            st.metric("Rounded Classified Finish", f"P{res['RoundedPosition']}")
        with m_col3:
            st.metric("Starting Grid", f"P{res['GridPosition']:.0f}")
        with m_col4:
            st.metric("Expected Status", res["ExpectedStatus"])

        # Probabilities & Intervals
        st.markdown("#### 📈 Outcome Probabilities & Forecast Intervals")
        p_col1, p_col2, p_col3, p_col4 = st.columns(4)
        with p_col1:
            st.metric("Podium Probability (Top 3)", f"{res['PodiumProbability']}%")
            st.progress(min(1.0, res["PodiumProbability"] / 100.0))
        with p_col2:
            st.metric("Points Finish (Top 10)", f"{res['PointsProbability']}%")
            st.progress(min(1.0, res["PointsProbability"] / 100.0))
        with p_col3:
            st.metric("Win Probability (P1)", f"{res['WinProbability']}%")
            st.progress(min(1.0, res["WinProbability"] / 100.0))
        with p_col4:
            st.metric("Empirical DNF Risk", f"{res['DNFRiskPercent']}%")
            st.progress(min(1.0, res["DNFRiskPercent"] / 100.0))

        # Confidence Intervals
        st.info(f"""
        **Forecast Confidence Intervals (Empirical $\\sigma = 2.35$ positions):**  
        • **80% Confidence Interval:** **P{res["CI_80"][0]:.1f}** to **P{res["CI_80"][1]:.1f}**  
        • **90% Confidence Interval:** **P{res["CI_90"][0]:.1f}** to **P{res["CI_90"][1]:.1f}**  
        *(Based on clean-finisher test residuals across 24 Grand Prix events).*
        """)

        # Input Feature Factor Summary
        st.markdown("#### 🔍 Underlying Feature Signals Fed to Model")
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        with f_col1:
            st.caption(
                f"**Driver Career Avg Finish:** P{sim_input['DriverCareerAvgFinish'].iloc[0]:.1f}"
            )
            st.caption(
                f"**Driver Recent Form (5 GPs):** P{sim_input['DriverRecentForm5'].iloc[0]:.1f}"
            )
        with f_col2:
            st.caption(
                f"**Constructor Recent Form (10 GPs):** P{sim_input['ConstructorRecentForm10'].iloc[0]:.1f}"
            )
            st.caption(
                f"**Constructor Win Rate:** {sim_input['ConstructorCareerWinRate'].iloc[0] * 100:.1f}%"
            )
        with f_col3:
            st.caption(
                f"**Qualifying Pace Ratio:** {sim_input['QualifyingPaceRatio'].iloc[0]:.4f}"
            )
            st.caption(f"**Gap to Pole:** +{sim_input['Q_DeltaToPole'].iloc[0]:.3f}s")
        with f_col4:
            st.caption(
                f"**Teammate Grid Delta:** {sim_input['TeammateGridDelta'].iloc[0]:+.1f} spots"
            )
            st.caption(
                f"**Circuit Experience:** {'Yes' if sim_input['DriverHasCircuitExperience'].iloc[0] == 1 else 'Rookie'}"
            )


# ==============================================================================
# TAB 2: FULL GRAND PRIX GRID REPLAY
# ==============================================================================
with tab_historical:
    st.subheader("🏁 Full Grand Prix Grid Replay")
    st.markdown(
        "Select any historical Grand Prix from 2018–2025 to run batch predictions across the entire starting grid."
    )

    available_seasons = sorted(df_all_features["Season"].unique(), reverse=True)
    selected_season = st.selectbox("Select Season", available_seasons, index=0)

    df_season = df_all_features[df_all_features["Season"] == selected_season].copy()
    available_replay_events = df_season.sort_values(by="Round")["EventName"].unique()
    selected_replay_event = st.selectbox(
        "Select Grand Prix Event", available_replay_events, index=0
    )

    df_event = (
        df_season[df_season["EventName"] == selected_replay_event]
        .sort_values(by="GridPosition")
        .reset_index(drop=True)
    )

    st.markdown(
        f"**Field Size:** `{len(df_event)}` cars on the pre-race starting grid."
    )

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        generate_btn = st.button(
            "🚀 Generate Full Grid Predictions",
            type="primary",
            use_container_width=True,
        )
    with col_info:
        st.caption(
            "Executes batch inference across the 46 pre-race features: starting grid, qualifying pace ratio, teammate delta, and shift(1) historical forms."
        )

    if generate_btn or "last_predictions" in st.session_state:
        try:
            df_preds = generate_event_predictions(pipeline, df_event)
            st.session_state["last_predictions"] = df_preds

            st.divider()

            # Display Interactive Grid vs Predicted Visualizer
            st.subheader("🏎️ Starting Grid vs. Predicted Finishing Position")
            fig_slope = plot_grid_vs_predicted(df_preds)
            st.plotly_chart(fig_slope, use_container_width=True)

            # Tabular Predictions
            st.subheader("📋 Grand Prix Prediction Classification")

            display_df = df_preds.copy()
            display_df["NetDelta"] = (
                display_df["GridPosition"] - display_df["PredictedPosition"]
            )
            display_df["ExpectedGainLoss"] = display_df["NetDelta"].apply(
                lambda x: (
                    f"+{x:.1f} spots"
                    if x > 0.3
                    else (f"{x:.1f} spots" if x < -0.3 else "Holds slot")
                )
            )

            cols_to_show = [
                "PredictedPosition",
                "RoundedPosition",
                "Driver",
                "Constructor",
                "GridPosition",
                "ExpectedGainLoss",
            ]
            if "ActualPosition" in display_df.columns:
                cols_to_show += ["ActualPosition", "Status", "AbsoluteError"]

            st.dataframe(
                display_df[cols_to_show].style.format(
                    {
                        "PredictedPosition": "P{:.2f}",
                        "GridPosition": "P{:.0f}",
                        "RoundedPosition": "P{:d}",
                    }
                ),
                use_container_width=True,
                height=500,
            )

            # Single Driver Deep-Dive Inspector
            st.divider()
            st.subheader("🔎 Individual Driver Pre-Race Inspector")
            inspect_driver = st.selectbox(
                "Select Driver to Inspect:", df_preds["Driver"].unique()
            )

            driver_row = df_preds[df_preds["Driver"] == inspect_driver].iloc[0]
            feat_row = df_event[
                df_event.get("FullName", df_event["DriverId"]) == inspect_driver
            ].iloc[0]

            d_col1, d_col2, d_col3, d_col4 = st.columns(4)
            with d_col1:
                st.metric("Starting Grid", f"P{driver_row['GridPosition']:.0f}")
            with d_col2:
                st.metric("Predicted Finish", f"P{driver_row['PredictedPosition']:.2f}")
            with d_col3:
                st.metric("Rounded Finish", f"P{driver_row['RoundedPosition']}")
            with d_col4:
                if "ActualPosition" in driver_row:
                    st.metric(
                        "Actual Classified",
                        f"P{driver_row['ActualPosition']:.0f}",
                        delta=f"{driver_row['AbsoluteError']:.2f} Error",
                    )
                else:
                    st.metric(
                        "Teammate Delta",
                        f"{feat_row.get('TeammateGridDelta', 0.0):+.1f} slots",
                    )

            st.markdown("**Key Input Signals for Prediction:**")
            col_s1, col_s2, col_s3, col_s4 = st.columns(4)
            with col_s1:
                st.caption(
                    f"**Qualifying Rank:** P{feat_row.get('QualifyingPosition', 'N/A')}"
                )
            with col_s2:
                st.caption(
                    f"**Pace Ratio to Pole:** {feat_row.get('QualifyingPaceRatio', 1.0):.4f}"
                )
            with col_s3:
                st.caption(
                    f"**Team Rolling Form (10 GPs):** P{feat_row.get('ConstructorRecentForm10', 10.0):.1f}"
                )
            with col_s4:
                st.caption(
                    f"**Driver Career Avg Finish:** P{feat_row.get('DriverCareerAvgFinish', 12.0):.1f}"
                )

        except (FileNotFoundError, KeyError, ValueError, RuntimeError) as e:
            st.error(f"Inference error during prediction generation: {e}")

st.divider()
st.warning("""
**⚠️ Operational Pre-Race Boundary Notice:**  
These predictions reflect pure pre-race expected finishing positions calculated before lights out. In-race safety cars, sudden weather shifts, tire degradation variance, mechanical retirements, and steward penalties will introduce real-world divergence from expected racing pace.
""")
