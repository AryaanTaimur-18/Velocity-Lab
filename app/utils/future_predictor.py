"""
Future Race Prediction Engine.
Constructs full 46-feature pre-race representations for upcoming or hypothetical Grand Prix scenarios,
populating historical driver/team baselines with optional user overrides, and generating verified predictions.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.feature_selection import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
)

# Standard mapping between Canonical Team and TeamId
CANONICAL_TEAM_TO_ID = {
    "Ferrari": "ferrari",
    "Red Bull Racing": "red_bull",
    "McLaren": "mclaren",
    "Mercedes": "mercedes",
    "Aston Martin": "aston_martin",
    "Alpine": "alpine",
    "Williams": "williams",
    "RB": "rb",
    "Haas F1 Team": "haas",
    "Sauber": "sauber",
}

# Empirical DNF risk by starting grid bucket based on historical 2018-2025 data
GRID_DNF_RISK_MAP = {
    "FrontRow (P1-P2)": 0.095,
    "Top5 (P3-P5)": 0.112,
    "Top10 (P6-P10)": 0.145,
    "Midfield (P11-P15)": 0.180,
    "Rear (P16-P20)": 0.198,
}


def get_latest_driver_profiles(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Extract latest historical profile for each driver across 2018-2025."""
    profiles: dict[str, dict[str, Any]] = {}
    if "GlobalEventId" not in df.columns:
        return profiles

    sorted_df = df.sort_values(by="GlobalEventId")
    for driver_id, group in sorted_df.groupby("DriverId"):
        latest = group.iloc[-1]
        profiles[str(driver_id)] = {
            "DriverId": str(driver_id),
            "FullName": latest.get(
                "FullName", str(driver_id).replace("_", " ").title()
            ),
            "Abbreviation": latest.get("Abbreviation", str(driver_id)[:3].upper()),
            "CanonicalTeam": latest.get("CanonicalTeam", "Ferrari"),
            "TeamId": latest.get("TeamId", "ferrari"),
            "DriverCareerAvgFinish": float(latest.get("DriverCareerAvgFinish", 10.5)),
            "DriverRecentForm3": float(latest.get("DriverRecentForm3", 10.5)),
            "DriverRecentForm5": float(latest.get("DriverRecentForm5", 10.5)),
            "DriverConsistency5": float(latest.get("DriverConsistency5", 5.0)),
            "DriverCareerPodiumRate": float(latest.get("DriverCareerPodiumRate", 0.15)),
            "DriverCareerTop10Rate": float(latest.get("DriverCareerTop10Rate", 0.50)),
            "DriverCareerDNFRate": float(latest.get("DriverCareerDNFRate", 0.15)),
            "DriverCareerAvgGrid": float(latest.get("DriverCareerAvgGrid", 10.5)),
            "DriverCareerRaces": float(latest.get("DriverCareerRaces", 50.0)),
            "DriverIsRookie": int(latest.get("DriverIsRookie", 0)),
            "DriverSeasonsActive": int(latest.get("DriverSeasonsActive", 3)),
        }
    return profiles


def get_latest_constructor_profiles(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Extract latest historical profile for each constructor across 2018-2025."""
    profiles: dict[str, dict[str, Any]] = {}
    if "GlobalEventId" not in df.columns:
        return profiles

    sorted_df = df.sort_values(by="GlobalEventId")
    for team, group in sorted_df.groupby("CanonicalTeam"):
        latest = group.iloc[-1]
        profiles[str(team)] = {
            "CanonicalTeam": str(team),
            "TeamId": CANONICAL_TEAM_TO_ID.get(
                str(team), str(latest.get("TeamId", "ferrari"))
            ),
            "ConstructorCareerAvgFinish": float(
                latest.get("ConstructorCareerAvgFinish", 9.5)
            ),
            "ConstructorRecentForm5": float(latest.get("ConstructorRecentForm5", 9.0)),
            "ConstructorRecentForm10": float(
                latest.get("ConstructorRecentForm10", 9.0)
            ),
            "ConstructorConsistency5": float(
                latest.get("ConstructorConsistency5", 4.5)
            ),
            "ConstructorCareerWinRate": float(
                latest.get("ConstructorCareerWinRate", 0.05)
            ),
            "ConstructorCareerPodiumRate": float(
                latest.get("ConstructorCareerPodiumRate", 0.20)
            ),
            "ConstructorCareerTop10Rate": float(
                latest.get("ConstructorCareerTop10Rate", 0.65)
            ),
            "ConstructorCareerDNFRate": float(
                latest.get("ConstructorCareerDNFRate", 0.16)
            ),
            "ConstructorCareerAvgGrid": float(
                latest.get("ConstructorCareerAvgGrid", 9.5)
            ),
        }
    return profiles


def build_future_race_input(
    driver_id: str = "leclerc",
    constructor: str = "Ferrari",
    grid_position: float = 4.0,
    qualifying_position: float = 4.0,
    event_name: str = "Monaco Grand Prix",
    driver_history_override: dict[str, Any] | None = None,
    constructor_history_override: dict[str, Any] | None = None,
    additional_features_override: dict[str, Any] | None = None,
    reference_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Construct a complete single-row feature DataFrame containing all 46 features required
    by the final production pipeline.
    """
    # 1. Base identity and team mapping
    team_id = CANONICAL_TEAM_TO_ID.get(
        constructor, constructor.lower().replace(" ", "_")
    )

    # 2. Derive starting grid indicators
    grid = float(grid_position)
    qual = float(qualifying_position)
    grid_vs_qual = grid - qual
    front_row = 1 if grid <= 2.0 else 0
    top5_grid = 1 if grid <= 5.0 else 0
    top10_grid = 1 if grid <= 10.0 else 0
    pit_start = 1 if grid >= 20.0 and qual < 20.0 else 0
    q2_reached = 1 if qual <= 15.0 else 0
    q3_reached = 1 if qual <= 10.0 else 0

    # Approximate pole delta based on qualifying position
    if qual == 1.0:
        q_delta = 0.0
        pace_ratio = 1.0
    else:
        # Typical F1 qualifying spread: ~0.15s per grid slot
        q_delta = min(3.5, 0.12 * (qual - 1.0))
        pace_ratio = 1.0 + (q_delta / 80.0)

    # 3. Pull historical driver stats (or defaults)
    d_stats = {
        "DriverCareerAvgFinish": 8.0,
        "DriverRecentForm3": 7.5,
        "DriverRecentForm5": 7.5,
        "DriverConsistency5": 4.5,
        "DriverCareerPodiumRate": 0.25,
        "DriverCareerTop10Rate": 0.75,
        "DriverCareerDNFRate": 0.14,
        "DriverCareerAvgGrid": 7.0,
        "DriverCareerRaces": 100.0,
        "DriverIsRookie": 0,
        "DriverSeasonsActive": 5,
        "FullName": driver_id.replace("_", " ").title(),
        "Abbreviation": driver_id[:3].upper(),
    }

    # 4. Pull historical constructor stats (or defaults)
    c_stats = {
        "ConstructorCareerAvgFinish": 7.5,
        "ConstructorRecentForm5": 7.0,
        "ConstructorRecentForm10": 7.5,
        "ConstructorConsistency5": 4.5,
        "ConstructorCareerWinRate": 0.10,
        "ConstructorCareerPodiumRate": 0.30,
        "ConstructorCareerTop10Rate": 0.80,
        "ConstructorCareerDNFRate": 0.18,
        "ConstructorCareerAvgGrid": 6.8,
    }

    if reference_df is not None:
        driver_profiles = get_latest_driver_profiles(reference_df)
        if driver_id in driver_profiles:
            d_stats.update(driver_profiles[driver_id])

        team_profiles = get_latest_constructor_profiles(reference_df)
        if constructor in team_profiles:
            c_stats.update(team_profiles[constructor])

    # Apply user overrides
    if driver_history_override:
        d_stats.update(driver_history_override)
    if constructor_history_override:
        c_stats.update(constructor_history_override)

    # Circuit historical averages
    driver_circuit_avg = d_stats.get(
        "DriverCircuitAvgFinish", d_stats["DriverCareerAvgFinish"]
    )
    team_circuit_avg = c_stats.get(
        "ConstructorCircuitAvgFinish", c_stats["ConstructorCareerAvgFinish"]
    )

    # 5. Assemble all 46 features expected by model pipeline
    row = {
        # Core Numerical Grid/Qualifying Features
        "GridPosition": grid,
        "QualifyingPosition": qual,
        "GridVsQualifying": grid_vs_qual,
        "QualifyingPaceRatio": pace_ratio,
        "Q_DeltaToPole": q_delta,
        "StartedFromPitLane": pit_start,
        "FrontRowStart": front_row,
        "Top5GridStart": top5_grid,
        "Top10GridStart": top10_grid,
        "Q2_Reached": q2_reached,
        "Q3_Reached": q3_reached,
        # Driver Historical Form (Shift-1)
        "DriverCareerAvgFinish": float(d_stats["DriverCareerAvgFinish"]),
        "DriverRecentForm3": float(d_stats["DriverRecentForm3"]),
        "DriverRecentForm5": float(d_stats["DriverRecentForm5"]),
        "DriverConsistency5": float(d_stats["DriverConsistency5"]),
        "DriverCareerPodiumRate": float(d_stats["DriverCareerPodiumRate"]),
        "DriverCareerTop10Rate": float(d_stats["DriverCareerTop10Rate"]),
        "DriverCareerDNFRate": float(d_stats["DriverCareerDNFRate"]),
        "DriverCareerAvgGrid": float(d_stats["DriverCareerAvgGrid"]),
        "DriverCareerRaces": float(d_stats["DriverCareerRaces"]),
        "DriverIsRookie": int(d_stats["DriverIsRookie"]),
        # Constructor Historical Form (Shift-1)
        "ConstructorCareerAvgFinish": float(c_stats["ConstructorCareerAvgFinish"]),
        "ConstructorRecentForm5": float(c_stats["ConstructorRecentForm5"]),
        "ConstructorRecentForm10": float(c_stats["ConstructorRecentForm10"]),
        "ConstructorConsistency5": float(c_stats["ConstructorConsistency5"]),
        "ConstructorCareerWinRate": float(c_stats["ConstructorCareerWinRate"]),
        "ConstructorCareerPodiumRate": float(c_stats["ConstructorCareerPodiumRate"]),
        "ConstructorCareerTop10Rate": float(c_stats["ConstructorCareerTop10Rate"]),
        "ConstructorCareerDNFRate": float(c_stats["ConstructorCareerDNFRate"]),
        "ConstructorCareerAvgGrid": float(c_stats["ConstructorCareerAvgGrid"]),
        # Circuit Context
        "DriverCircuitAvgFinish": float(driver_circuit_avg),
        "DriverHasCircuitExperience": 1
        if float(d_stats["DriverCareerRaces"]) > 10
        else 0,
        "ConstructorCircuitAvgFinish": float(team_circuit_avg),
        # Teammate & Machine Relative
        "TeammateGridDelta": 0.0,
        # Temporal & Calendar Context
        "SeasonProgress": 0.5,
        "RacesBeforeEvent": 12,
        "SeasonPhase_Early": 0,
        "SeasonPhase_Late": 0,
        "DriverSeasonsActive": int(d_stats["DriverSeasonsActive"]),
        # Sprint Features
        "HasSprint": 0,
        "SprintPosition_Cleaned": 0.0,
        "SprintPoints_Cleaned": 0.0,
        # Categoricals
        "CanonicalTeam": constructor,
        "TeamId": team_id,
        "DriverId": driver_id,
        "EventName": event_name,
        # Partition Meta
        "Season": 2026,
        # Presentation Meta
        "FullName": d_stats.get("FullName", driver_id.replace("_", " ").title()),
        "Abbreviation": d_stats.get("Abbreviation", driver_id[:3].upper()),
    }

    if additional_features_override:
        row.update(additional_features_override)

    return pd.DataFrame([row])


def predict_future_race(
    pipeline: Pipeline,
    df_future_input: pd.DataFrame,
) -> dict[str, Any]:
    """
    Generate rich predictions and probabilistic intervals for an upcoming race scenario.
    """
    req_cols = SELECTED_NUMERICAL_FEATURES + SELECTED_CATEGORICAL_FEATURES
    req_cols_with_meta = list(dict.fromkeys(req_cols + ["Season"]))

    X = df_future_input[req_cols_with_meta].copy()
    raw_pred = float(pipeline.predict(X)[0])
    clipped_pred = float(np.clip(raw_pred, 1.0, 20.0))
    rounded_pred = int(np.round(clipped_pred))

    grid = float(df_future_input["GridPosition"].iloc[0])
    net_delta = grid - clipped_pred

    # Historical empirical standard error for clean finishes is ~2.35 positions
    se_clean = 2.35
    ci_80_lower = max(1.0, round(clipped_pred - 1.28 * se_clean, 1))
    ci_80_upper = min(20.0, round(clipped_pred + 1.28 * se_clean, 1))
    ci_90_lower = max(1.0, round(clipped_pred - 1.645 * se_clean, 1))
    ci_90_upper = min(20.0, round(clipped_pred + 1.645 * se_clean, 1))

    # Empirical finish distribution probabilities using Gaussian CDF
    from scipy.stats import norm

    prob_p1 = float(norm.cdf(1.5, loc=clipped_pred, scale=se_clean))
    prob_podium = float(norm.cdf(3.5, loc=clipped_pred, scale=se_clean))
    prob_top10 = float(norm.cdf(10.5, loc=clipped_pred, scale=se_clean))

    # DNF Hazard assessment
    if grid <= 2:
        dnf_bucket = "FrontRow (P1-P2)"
    elif grid <= 5:
        dnf_bucket = "Top5 (P3-P5)"
    elif grid <= 10:
        dnf_bucket = "Top10 (P6-P10)"
    elif grid <= 15:
        dnf_bucket = "Midfield (P11-P15)"
    else:
        dnf_bucket = "Rear (P16-P20)"

    driver_dnf_rate = float(
        df_future_input.get("DriverCareerDNFRate", pd.Series([0.15])).iloc[0]
    )
    team_dnf_rate = float(
        df_future_input.get("ConstructorCareerDNFRate", pd.Series([0.15])).iloc[0]
    )
    grid_dnf_risk = GRID_DNF_RISK_MAP[dnf_bucket]
    blended_dnf_risk = float(
        0.5 * grid_dnf_risk + 0.3 * driver_dnf_rate + 0.2 * team_dnf_rate
    )

    return {
        "Driver": df_future_input.get(
            "FullName", pd.Series([df_future_input["DriverId"].iloc[0]])
        ).iloc[0],
        "DriverId": df_future_input["DriverId"].iloc[0],
        "Constructor": df_future_input["CanonicalTeam"].iloc[0],
        "EventName": df_future_input["EventName"].iloc[0],
        "GridPosition": grid,
        "QualifyingPosition": float(df_future_input["QualifyingPosition"].iloc[0]),
        "PredictedPosition": round(clipped_pred, 2),
        "RoundedPosition": rounded_pred,
        "NetDelta": round(net_delta, 2),
        "ExpectedStatus": "Classified Finish (Expected)"
        if blended_dnf_risk < 0.25
        else "Moderate DNF Hazard",
        "CI_80": (ci_80_lower, ci_80_upper),
        "CI_90": (ci_90_lower, ci_90_upper),
        "WinProbability": round(prob_p1 * 100, 1),
        "PodiumProbability": round(prob_podium * 100, 1),
        "PointsProbability": round(prob_top10 * 100, 1),
        "DNFRiskPercent": round(blended_dnf_risk * 100, 1),
        "DNFBucket": dnf_bucket,
    }
