"""
F1 Racing Analytics & Prediction System - Historical Analytics Page
Provides interactive exploration across 8 seasons of Formula 1 racing data.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.charts import DARK_LAYOUT
from app.utils.data_loader import load_historical_data
from app.utils.formatting import inject_custom_css

st.set_page_config(
    page_title="Historical Analytics — F1", page_icon="📊", layout="wide"
)
inject_custom_css()

st.title("📊 Historical Formula 1 Analytics (2018–2025)")
st.markdown(
    "Explore verified historical race outcomes, driver performance trends, and constructor hierarchies across 171 Grand Prix events."
)

df = load_historical_data()

# Sidebar Filters
st.sidebar.header("🔍 Global Filters")
all_seasons = sorted(df["Season"].unique(), reverse=True)
selected_season = st.sidebar.selectbox(
    "Season", ["All Seasons"] + list(all_seasons), index=0
)

if selected_season != "All Seasons":
    df_filtered = df[df["Season"] == selected_season].copy()
else:
    df_filtered = df.copy()

all_constructors = sorted(df_filtered["CanonicalTeam"].dropna().unique())
selected_team = st.sidebar.selectbox(
    "Constructor", ["All Constructors"] + list(all_constructors), index=0
)

if selected_team != "All Constructors":
    df_filtered = df_filtered[df_filtered["CanonicalTeam"] == selected_team]

all_drivers = sorted(df_filtered["FullName"].dropna().unique())
selected_driver = st.sidebar.selectbox(
    "Driver", ["All Drivers"] + list(all_drivers), index=0
)

if selected_driver != "All Drivers":
    df_filtered = df_filtered[df_filtered["FullName"] == selected_driver]

st.markdown(
    f"**Viewing:** `{len(df_filtered):,}` driver race records across `{df_filtered['Round'].nunique() if selected_season != 'All Seasons' else df_filtered['GlobalEventId'].nunique() if 'GlobalEventId' in df_filtered.columns else 171}` Grand Prix events."
)

# Analytics Tabs
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🏆 Championship & Race Analytics",
        "🏎️ Driver Performance",
        "🏭 Constructor Dynamics",
        "📍 Circuit Profiles",
    ]
)

# TAB 1: Championship & Race Analytics
with tab1:
    st.subheader("Championship Finishing Distributions & Podium Conversions")

    col1, col2 = st.columns(2)
    with col1:
        # Podium counts by constructor
        podium_df = (
            df_filtered[df_filtered["FinalPosition"] <= 3.0]
            .groupby("CanonicalTeam")["FinalPosition"]
            .count()
            .reset_index()
        )
        podium_df.columns = ["Constructor", "Podium_Count"]
        podium_df = podium_df.sort_values(by="Podium_Count", ascending=False).head(10)

        fig_podiums = px.bar(
            podium_df,
            x="Constructor",
            y="Podium_Count",
            color="Podium_Count",
            color_continuous_scale="Reds",
            title="<b>Podium Finishes (P1–P3) by Constructor</b>",
            text_auto=True,
        )
        fig_podiums.update_layout(**DARK_LAYOUT, coloraxis_showscale=False, height=400)
        st.plotly_chart(fig_podiums, use_container_width=True)

    with col2:
        # Starting Grid vs Finishing Position Scatter
        fig_scatter = px.scatter(
            df_filtered,
            x="GridPosition",
            y="FinalPosition",
            color="CanonicalTeam",
            opacity=0.6,
            title="<b>Starting Grid vs. Final Finishing Position</b>",
            hover_data=["FullName", "EventName", "Season"],
        )
        fig_scatter.add_trace(
            go.Scatter(
                x=[1, 20],
                y=[1, 20],
                mode="lines",
                line={"color": "#ffffff", "dash": "dash"},
                name="1:1 Parity",
            )
        )
        fig_scatter.update_layout(**DARK_LAYOUT, height=400, showlegend=False)
        st.plotly_chart(fig_scatter, use_container_width=True)

    # Detailed data table
    with st.expander("📄 View Filtered Historical Records"):
        display_cols = [
            "Season",
            "Round",
            "EventName",
            "FullName",
            "CanonicalTeam",
            "GridPosition",
            "QualifyingPosition",
            "FinalPosition",
            "Status",
            "Points",
        ]
        st.dataframe(
            df_filtered[display_cols].sort_values(
                by=["Season", "Round", "FinalPosition"]
            ),
            use_container_width=True,
        )


# TAB 2: Driver Performance
with tab2:
    st.subheader("Driver Performance Profiling")

    driver_name = (
        selected_driver if selected_driver != "All Drivers" else "Max Verstappen"
    )
    df_driver = (
        df[df["FullName"] == driver_name]
        .sort_values(by=["Season", "Round"])
        .reset_index(drop=True)
    )

    st.markdown(
        f"#### Career Performance: **{driver_name}** ({len(df_driver)} Starts, {df_driver['Season'].min()}–{df_driver['Season'].max()})"
    )

    d_col1, d_col2, d_col3, d_col4 = st.columns(4)
    with d_col1:
        st.metric("Avg Grid Position", f"P{df_driver['GridPosition'].mean():.1f}")
    with d_col2:
        st.metric("Avg Finish Position", f"P{df_driver['FinalPosition'].mean():.1f}")
    with d_col3:
        st.metric("Total Podiums", f"{(df_driver['FinalPosition'] <= 3).sum()}")
    with d_col4:
        st.metric("Total Victories", f"{(df_driver['FinalPosition'] == 1).sum()}")

    # Timeline of Finishes
    fig_timeline = px.line(
        df_driver,
        x="EventName",
        y="FinalPosition",
        color="Season",
        markers=True,
        title=f"<b>Finishing Position Timeline — {driver_name}</b>",
        hover_data=["Season", "GridPosition", "Status"],
    )
    fig_timeline.update_layout(
        **DARK_LAYOUT,
        yaxis={"title": "Finishing Position", "autorange": "reversed", "dtick": 2},
        xaxis={"title": "Grand Prix", "tickangle": 45},
        height=450,
    )
    st.plotly_chart(fig_timeline, use_container_width=True)


# TAB 3: Constructor Dynamics
with tab3:
    st.subheader("Constructor Machinery & Performance Tiers")

    team_summary = (
        df.groupby("CanonicalTeam")
        .agg(
            Starts=("FinalPosition", "count"),
            AvgFinish=("FinalPosition", "mean"),
            AvgGrid=("GridPosition", "mean"),
            Podiums=("FinalPosition", lambda x: (x <= 3).sum()),
            Wins=("FinalPosition", lambda x: (x == 1).sum()),
            DNFRate=("DNF", lambda x: x.mean() * 100),
        )
        .reset_index()
        .sort_values(by="AvgFinish")
    )

    st.dataframe(
        team_summary.style.format(
            {
                "AvgFinish": "{:.2f}",
                "AvgGrid": "{:.2f}",
                "DNFRate": "{:.1f}%",
            }
        ),
        use_container_width=True,
    )

    # Boxplot of team finishing variance
    top_teams = team_summary.head(8)["CanonicalTeam"].tolist()
    df_box = df[df["CanonicalTeam"].isin(top_teams)]

    fig_box = px.box(
        df_box,
        x="CanonicalTeam",
        y="FinalPosition",
        color="CanonicalTeam",
        title="<b>Finishing Position Variance by Major Constructor (2018–2025)</b>",
        points="outliers",
    )
    fig_box.update_layout(
        **DARK_LAYOUT,
        yaxis={"title": "Final Position", "autorange": "reversed", "dtick": 2},
        showlegend=False,
        height=450,
    )
    st.plotly_chart(fig_box, use_container_width=True)


# TAB 4: Circuit Profiles
with tab4:
    st.subheader("Circuit-Specific Volatility & Overtaking Dynamics")

    circuit_summary = (
        df.groupby("EventName")
        .agg(
            GrandPrixCount=("Round", "nunique"),
            TotalEntries=("FinalPosition", "count"),
            AvgPositionChange=(
                "FinalPosition",
                lambda x: np.mean(np.abs(x - df.loc[x.index, "GridPosition"])),
            ),
            DNFRate=("DNF", lambda x: x.mean() * 100),
        )
        .reset_index()
        .sort_values(by="AvgPositionChange", ascending=False)
    )

    col_c1, col_c2 = st.columns([3, 2])
    with col_c1:
        fig_circ = px.bar(
            circuit_summary.head(15),
            x="EventName",
            y="AvgPositionChange",
            color="AvgPositionChange",
            color_continuous_scale="Blues",
            title="<b>Circuits with Highest Average Position Volatility (|Grid - Finish|)</b>",
            text_auto=".2f",
        )
        fig_circ.update_layout(**DARK_LAYOUT, coloraxis_showscale=False, height=450)
        st.plotly_chart(fig_circ, use_container_width=True)

    with col_c2:
        st.markdown("""
        **Circuit Insights:**
        - **High-Volatility Circuits (e.g. Interlagos, Spa, COTA):** Wide straights, weather unpredictability, and DRS zones produce large average position swings.
        - **Processional Circuits (e.g. Monaco, Hungaroring):** Track geometry severely penalizes overtaking. Starting grid positions exhibit high stickiness ($r > 0.70$).
        """)
        st.dataframe(
            circuit_summary[["EventName", "AvgPositionChange", "DNFRate"]].head(10),
            use_container_width=True,
        )
