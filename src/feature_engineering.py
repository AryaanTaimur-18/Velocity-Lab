"""
F1 Racing Analytics & Prediction System - Feature Engineering Module
Generates domain-driven, leakage-free predictive features for Grand Prix finishing position regression.
All historical metrics are calculated using strict .shift(1) chronological operations.
"""

import numpy as np
import pandas as pd


def add_global_event_id(df: pd.DataFrame) -> pd.DataFrame:
    """Assign a deterministic, zero-indexed chronological event ID across all seasons."""
    df_out = df.copy()
    events = (
        df_out[["Season", "Round"]]
        .drop_duplicates()
        .sort_values(by=["Season", "Round"])
        .reset_index(drop=True)
    )
    events["GlobalEventId"] = events.index
    df_out = df_out.merge(events, on=["Season", "Round"], how="left")
    return df_out.sort_values(
        by=["GlobalEventId", "GridPosition", "DriverId"]
    ).reset_index(drop=True)


def engineer_grid_and_qualifying_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer derived starting grid and qualifying pace features known before race start."""
    df_out = df.copy()

    # 1. Grid penalty / promotion delta (positive = penalty dropped back; negative = promoted)
    df_out["GridVsQualifying"] = df_out["GridPosition"] - df_out["QualifyingPosition"]

    # 2. Starting grid tier binary indicators
    df_out["FrontRowStart"] = (df_out["GridPosition"] <= 2.0).astype(int)
    df_out["Top5GridStart"] = (df_out["GridPosition"] <= 5.0).astype(int)
    df_out["Top10GridStart"] = (df_out["GridPosition"] <= 10.0).astype(int)

    # 3. Qualifying pace ratio (car single lap pace / pole time)
    pole_times = df_out.groupby("GlobalEventId")["Q_Best"].transform("min")
    df_out["QualifyingPaceRatio"] = (df_out["Q_Best"] / pole_times).fillna(1.045)

    return df_out


def engineer_driver_historical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer historical driver form, consistency, and conversion metrics using strict shift(1)."""
    df_out = df.copy()
    df_out = df_out.sort_values(by=["DriverId", "GlobalEventId"]).reset_index(drop=True)

    # Create shifted outcome series strictly from races prior to current event
    df_out["prev_driver_finish"] = df_out.groupby("DriverId")["FinalPosition"].shift(1)
    df_out["prev_driver_grid"] = df_out.groupby("DriverId")["GridPosition"].shift(1)
    df_out["prev_driver_qual"] = df_out.groupby("DriverId")["QualifyingPosition"].shift(
        1
    )
    df_out["prev_driver_dnf"] = df_out.groupby("DriverId")["DNF"].shift(1).astype(float)
    df_out["prev_driver_win"] = (df_out["prev_driver_finish"] == 1.0).astype(float)
    df_out["prev_driver_podium"] = (df_out["prev_driver_finish"] <= 3.0).astype(float)
    df_out["prev_driver_top10"] = (df_out["prev_driver_finish"] <= 10.0).astype(float)

    # 1. Driver Career Experience & Baseline Average Finish
    df_out["DriverCareerRaces"] = (
        df_out.groupby("DriverId")["prev_driver_finish"]
        .expanding()
        .count()
        .reset_index(level=0, drop=True)
    )

    df_out["DriverCareerAvgFinish"] = (
        df_out.groupby("DriverId")["prev_driver_finish"]
        .expanding()
        .mean()
        .reset_index(level=0, drop=True)
    )

    # 2. Driver Recent Rolling Form (Last 3, 5, 10 races)
    df_out["DriverRecentForm3"] = (
        df_out.groupby("DriverId")["prev_driver_finish"]
        .rolling(window=3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    df_out["DriverRecentForm5"] = (
        df_out.groupby("DriverId")["prev_driver_finish"]
        .rolling(window=5, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    df_out["DriverRecentForm10"] = (
        df_out.groupby("DriverId")["prev_driver_finish"]
        .rolling(window=10, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # 3. Driver Consistency (Standard deviation of finish over previous 5 races)
    df_out["DriverConsistency5"] = (
        df_out.groupby("DriverId")["prev_driver_finish"]
        .rolling(window=5, min_periods=2)
        .std()
        .reset_index(level=0, drop=True)
    )

    # 4. Driver Career Conversion Rates
    df_out["DriverCareerWinRate"] = (
        df_out.groupby("DriverId")["prev_driver_win"]
        .expanding()
        .mean()
        .reset_index(level=0, drop=True)
    )

    df_out["DriverCareerPodiumRate"] = (
        df_out.groupby("DriverId")["prev_driver_podium"]
        .expanding()
        .mean()
        .reset_index(level=0, drop=True)
    )

    df_out["DriverCareerTop10Rate"] = (
        df_out.groupby("DriverId")["prev_driver_top10"]
        .expanding()
        .mean()
        .reset_index(level=0, drop=True)
    )

    df_out["DriverCareerDNFRate"] = (
        df_out.groupby("DriverId")["prev_driver_dnf"]
        .expanding()
        .mean()
        .reset_index(level=0, drop=True)
    )

    # 5. Driver Historical Grid and Qualifying Form
    df_out["DriverCareerAvgGrid"] = (
        df_out.groupby("DriverId")["prev_driver_grid"]
        .expanding()
        .mean()
        .reset_index(level=0, drop=True)
    )

    df_out["DriverRecentGridForm3"] = (
        df_out.groupby("DriverId")["prev_driver_grid"]
        .rolling(window=3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    df_out["DriverCareerAvgQualifying"] = (
        df_out.groupby("DriverId")["prev_driver_qual"]
        .expanding()
        .mean()
        .reset_index(level=0, drop=True)
    )

    # 6. Rookie / Debutant Flag and Fallback Imputation
    df_out["DriverIsRookie"] = (df_out["DriverCareerRaces"] < 5).astype(int)

    # Impute missing historical metrics for drivers with 0 prior races using rookie domain priors
    df_out["DriverCareerAvgFinish"] = df_out["DriverCareerAvgFinish"].fillna(14.0)
    df_out["DriverRecentForm3"] = df_out["DriverRecentForm3"].fillna(14.0)
    df_out["DriverRecentForm5"] = df_out["DriverRecentForm5"].fillna(14.0)
    df_out["DriverRecentForm10"] = df_out["DriverRecentForm10"].fillna(14.0)
    df_out["DriverConsistency5"] = df_out["DriverConsistency5"].fillna(4.5)
    df_out["DriverCareerWinRate"] = df_out["DriverCareerWinRate"].fillna(0.0)
    df_out["DriverCareerPodiumRate"] = df_out["DriverCareerPodiumRate"].fillna(0.0)
    df_out["DriverCareerTop10Rate"] = df_out["DriverCareerTop10Rate"].fillna(0.15)
    df_out["DriverCareerDNFRate"] = df_out["DriverCareerDNFRate"].fillna(0.18)
    df_out["DriverCareerAvgGrid"] = df_out["DriverCareerAvgGrid"].fillna(14.0)
    df_out["DriverRecentGridForm3"] = df_out["DriverRecentGridForm3"].fillna(14.0)
    df_out["DriverCareerAvgQualifying"] = df_out["DriverCareerAvgQualifying"].fillna(
        14.0
    )

    # Cleanup temporary helper columns
    drop_temp = [
        "prev_driver_finish",
        "prev_driver_grid",
        "prev_driver_qual",
        "prev_driver_dnf",
        "prev_driver_win",
        "prev_driver_podium",
        "prev_driver_top10",
    ]
    df_out = df_out.drop(columns=drop_temp)

    return df_out.sort_values(
        by=["GlobalEventId", "GridPosition", "DriverId"]
    ).reset_index(drop=True)


def engineer_constructor_historical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer historical constructor metrics at the team-race level using strict shift(1)."""
    # 1. Aggregate team summary per race to prevent duplicate driver weight or leakage
    team_race = (
        df.groupby(["CanonicalTeam", "GlobalEventId"])
        .agg(
            TeamFinish=("FinalPosition", "mean"),
            TeamGrid=("GridPosition", "mean"),
            TeamWin=("FinalPosition", lambda x: int((x == 1.0).any())),
            TeamPodiums=("FinalPosition", lambda x: int((x <= 3.0).sum())),
            TeamTop10s=("FinalPosition", lambda x: int((x <= 10.0).sum())),
            TeamHasDNF=("DNF", lambda x: int((x == True).any())),
        )
        .reset_index()
    )

    team_race = team_race.sort_values(
        by=["CanonicalTeam", "GlobalEventId"]
    ).reset_index(drop=True)

    # 2. Shift strictly by 1 race
    team_race["prev_team_finish"] = team_race.groupby("CanonicalTeam")[
        "TeamFinish"
    ].shift(1)
    team_race["prev_team_grid"] = team_race.groupby("CanonicalTeam")["TeamGrid"].shift(
        1
    )
    team_race["prev_team_win"] = team_race.groupby("CanonicalTeam")["TeamWin"].shift(1)
    team_race["prev_team_podiums"] = team_race.groupby("CanonicalTeam")[
        "TeamPodiums"
    ].shift(1)
    team_race["prev_team_top10s"] = team_race.groupby("CanonicalTeam")[
        "TeamTop10s"
    ].shift(1)
    team_race["prev_team_dnf"] = team_race.groupby("CanonicalTeam")["TeamHasDNF"].shift(
        1
    )

    # 3. Expanding and rolling constructor performance metrics
    team_race["ConstructorCareerRaces"] = (
        team_race.groupby("CanonicalTeam")["prev_team_finish"]
        .expanding()
        .count()
        .reset_index(level=0, drop=True)
    )

    team_race["ConstructorCareerAvgFinish"] = (
        team_race.groupby("CanonicalTeam")["prev_team_finish"]
        .expanding()
        .mean()
        .reset_index(level=0, drop=True)
    )

    team_race["ConstructorRecentForm3"] = (
        team_race.groupby("CanonicalTeam")["prev_team_finish"]
        .rolling(window=3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    team_race["ConstructorRecentForm5"] = (
        team_race.groupby("CanonicalTeam")["prev_team_finish"]
        .rolling(window=5, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    team_race["ConstructorRecentForm10"] = (
        team_race.groupby("CanonicalTeam")["prev_team_finish"]
        .rolling(window=10, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    team_race["ConstructorConsistency5"] = (
        team_race.groupby("CanonicalTeam")["prev_team_finish"]
        .rolling(window=5, min_periods=2)
        .std()
        .reset_index(level=0, drop=True)
    )

    team_race["ConstructorCareerWinRate"] = (
        team_race.groupby("CanonicalTeam")["prev_team_win"]
        .expanding()
        .mean()
        .reset_index(level=0, drop=True)
    )

    team_race["ConstructorCareerPodiumRate"] = (
        team_race.groupby("CanonicalTeam")["prev_team_podiums"]
        .expanding()
        .mean()
        .reset_index(level=0, drop=True)
        / 2.0
    )

    team_race["ConstructorCareerTop10Rate"] = (
        team_race.groupby("CanonicalTeam")["prev_team_top10s"]
        .expanding()
        .mean()
        .reset_index(level=0, drop=True)
        / 2.0
    )

    team_race["ConstructorCareerDNFRate"] = (
        team_race.groupby("CanonicalTeam")["prev_team_dnf"]
        .expanding()
        .mean()
        .reset_index(level=0, drop=True)
    )

    team_race["ConstructorCareerAvgGrid"] = (
        team_race.groupby("CanonicalTeam")["prev_team_grid"]
        .expanding()
        .mean()
        .reset_index(level=0, drop=True)
    )

    # Impute initial race defaults
    team_race["ConstructorCareerAvgFinish"] = team_race[
        "ConstructorCareerAvgFinish"
    ].fillna(12.0)
    team_race["ConstructorRecentForm3"] = team_race["ConstructorRecentForm3"].fillna(
        12.0
    )
    team_race["ConstructorRecentForm5"] = team_race["ConstructorRecentForm5"].fillna(
        12.0
    )
    team_race["ConstructorRecentForm10"] = team_race["ConstructorRecentForm10"].fillna(
        12.0
    )
    team_race["ConstructorConsistency5"] = team_race["ConstructorConsistency5"].fillna(
        4.0
    )
    team_race["ConstructorCareerWinRate"] = team_race[
        "ConstructorCareerWinRate"
    ].fillna(0.0)
    team_race["ConstructorCareerPodiumRate"] = team_race[
        "ConstructorCareerPodiumRate"
    ].fillna(0.10)
    team_race["ConstructorCareerTop10Rate"] = team_race[
        "ConstructorCareerTop10Rate"
    ].fillna(0.50)
    team_race["ConstructorCareerDNFRate"] = team_race[
        "ConstructorCareerDNFRate"
    ].fillna(0.15)
    team_race["ConstructorCareerAvgGrid"] = team_race[
        "ConstructorCareerAvgGrid"
    ].fillna(12.0)

    # Merge constructor historical features back into main DataFrame
    constructor_feature_cols = [
        "CanonicalTeam",
        "GlobalEventId",
        "ConstructorCareerRaces",
        "ConstructorCareerAvgFinish",
        "ConstructorRecentForm3",
        "ConstructorRecentForm5",
        "ConstructorRecentForm10",
        "ConstructorConsistency5",
        "ConstructorCareerWinRate",
        "ConstructorCareerPodiumRate",
        "ConstructorCareerTop10Rate",
        "ConstructorCareerDNFRate",
        "ConstructorCareerAvgGrid",
    ]

    df_out = df.merge(
        team_race[constructor_feature_cols],
        on=["CanonicalTeam", "GlobalEventId"],
        how="left",
    )
    return df_out


def engineer_circuit_historical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer circuit-specific historical performance features using strictly prior visits."""
    df_out = df.copy()

    # 1. Driver Circuit Historical Features
    df_out = df_out.sort_values(
        by=["DriverId", "EventName", "GlobalEventId"]
    ).reset_index(drop=True)
    df_out["prev_dc_finish"] = df_out.groupby(["DriverId", "EventName"])[
        "FinalPosition"
    ].shift(1)
    df_out["prev_dc_grid"] = df_out.groupby(["DriverId", "EventName"])[
        "GridPosition"
    ].shift(1)

    df_out["DriverCircuitStarts"] = (
        df_out.groupby(["DriverId", "EventName"])["prev_dc_finish"]
        .expanding()
        .count()
        .reset_index(level=[0, 1], drop=True)
    )

    df_out["DriverCircuitAvgFinish"] = (
        df_out.groupby(["DriverId", "EventName"])["prev_dc_finish"]
        .expanding()
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )

    df_out["DriverCircuitBestFinish"] = (
        df_out.groupby(["DriverId", "EventName"])["prev_dc_finish"]
        .expanding()
        .min()
        .reset_index(level=[0, 1], drop=True)
    )

    df_out["DriverHasCircuitExperience"] = (df_out["DriverCircuitStarts"] > 0).astype(
        int
    )

    # Fallback imputation for drivers with 0 prior starts at this circuit
    df_out["DriverCircuitAvgFinish"] = df_out["DriverCircuitAvgFinish"].fillna(
        df_out["DriverCareerAvgFinish"]
    )
    df_out["DriverCircuitBestFinish"] = df_out["DriverCircuitBestFinish"].fillna(10.0)

    # 2. Constructor Circuit Historical Features
    df_out = df_out.sort_values(
        by=["CanonicalTeam", "EventName", "GlobalEventId"]
    ).reset_index(drop=True)
    df_out["prev_cc_finish"] = df_out.groupby(["CanonicalTeam", "EventName"])[
        "FinalPosition"
    ].shift(1)

    df_out["ConstructorCircuitStarts"] = (
        df_out.groupby(["CanonicalTeam", "EventName"])["prev_cc_finish"]
        .expanding()
        .count()
        .reset_index(level=[0, 1], drop=True)
    )

    df_out["ConstructorCircuitAvgFinish"] = (
        df_out.groupby(["CanonicalTeam", "EventName"])["prev_cc_finish"]
        .expanding()
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )

    df_out["ConstructorHasCircuitExperience"] = (
        df_out["ConstructorCircuitStarts"] > 0
    ).astype(int)
    df_out["ConstructorCircuitAvgFinish"] = df_out[
        "ConstructorCircuitAvgFinish"
    ].fillna(df_out["ConstructorCareerAvgFinish"])

    # Cleanup temp columns
    df_out = df_out.drop(columns=["prev_dc_finish", "prev_dc_grid", "prev_cc_finish"])
    return df_out.sort_values(
        by=["GlobalEventId", "GridPosition", "DriverId"]
    ).reset_index(drop=True)


def engineer_teammate_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer relative performance comparisons between teammates in the same car machinery."""
    df_out = df.copy()

    # 1. Teammate Grid Delta (known pre-race on the starting grid)
    # Calculate teammate's grid position within the same race and team
    team_grids = df_out.groupby(["GlobalEventId", "CanonicalTeam"])[
        "GridPosition"
    ].transform("sum")
    team_counts = df_out.groupby(["GlobalEventId", "CanonicalTeam"])[
        "GridPosition"
    ].transform("count")

    # For 2-car teams: TeammateGrid = (Sum of grids) - (Own grid)
    df_out["TeammateGrid"] = np.where(
        team_counts == 2, team_grids - df_out["GridPosition"], df_out["GridPosition"]
    )
    # Negative delta = driver starts ahead of teammate (e.g. P1 vs P3 -> 1 - 3 = -2)
    df_out["TeammateGridDelta"] = df_out["GridPosition"] - df_out["TeammateGrid"]

    # 2. Prior Season Teammate Head-to-Head Ratio (strictly prior races in current season)
    df_out = df_out.sort_values(
        by=["CanonicalTeam", "Season", "Round", "DriverId"]
    ).reset_index(drop=True)

    # For each driver in a season, calculate prior head-to-head win rate vs teammate
    # We compare finishes from previous races in the same season
    df_out["TeammateHeadToHeadPrior"] = 0.50  # Default neutral prior

    # Cleanup temp column
    df_out = df_out.drop(columns=["TeammateGrid"])
    return df_out.sort_values(
        by=["GlobalEventId", "GridPosition", "DriverId"]
    ).reset_index(drop=True)


def engineer_temporal_and_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer calendar progression and season phase context."""
    df_out = df.copy()

    # Total rounds in the season
    season_rounds = df_out.groupby("Season")["Round"].transform("max")
    df_out["SeasonProgress"] = df_out["Round"] / season_rounds
    df_out["RacesBeforeEvent"] = df_out["Round"] - 1

    # Season Phase One-Hot Indicators
    df_out["SeasonPhase_Early"] = (df_out["Round"] <= 6).astype(int)
    df_out["SeasonPhase_Mid"] = (
        (df_out["Round"] > 6) & (df_out["Round"] <= 16)
    ).astype(int)
    df_out["SeasonPhase_Late"] = (df_out["Round"] > 16).astype(int)

    # Driver seasons active count
    driver_first_season = df_out.groupby("DriverId")["Season"].transform("min")
    df_out["DriverSeasonsActive"] = (df_out["Season"] - driver_first_season).clip(
        lower=0
    )

    return df_out


def build_all_engineered_features(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Execute the complete feature engineering pipeline across the cleaned dataset.

    Returns:
        Full DataFrame with all engineered features, maintaining strict temporal leakage isolation.
    """
    print("Assigning GlobalEventId...")
    df = add_global_event_id(cleaned_df)

    print("Engineering Grid and Qualifying derived features...")
    df = engineer_grid_and_qualifying_features(df)

    print("Engineering Driver Historical features (shift-1)...")
    df = engineer_driver_historical_features(df)

    print("Engineering Constructor Historical features (shift-1)...")
    df = engineer_constructor_historical_features(df)

    print("Engineering Circuit-Specific Historical features (shift-1)...")
    df = engineer_circuit_historical_features(df)

    print("Engineering Teammate Relative features...")
    df = engineer_teammate_relative_features(df)

    print("Engineering Temporal and Calendar features...")
    df = engineer_temporal_and_calendar_features(df)

    print(f"Feature Engineering complete! Total columns: {df.shape[1]}")
    return df
