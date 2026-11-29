"""
F1 Racing Analytics & Prediction System - Feature Selection Module
Performs statistical screening, redundancy analysis, and selects the final
optimal feature subset for Phase 6 regression modeling.
Strictly executed using training partition data only.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression

# 1. Final Selected Feature Set (Optimized for Phase 6 Regression)
SELECTED_NUMERICAL_FEATURES = [
    # Grid & Qualifying Core
    "GridPosition",
    "QualifyingPosition",
    "GridVsQualifying",
    "QualifyingPaceRatio",
    "Q_DeltaToPole",
    "StartedFromPitLane",
    "FrontRowStart",
    "Top5GridStart",
    "Top10GridStart",
    "Q2_Reached",
    "Q3_Reached",
    # Driver Historical Form (Shift-1)
    "DriverCareerAvgFinish",
    "DriverRecentForm3",
    "DriverRecentForm5",
    "DriverConsistency5",
    "DriverCareerPodiumRate",
    "DriverCareerTop10Rate",
    "DriverCareerDNFRate",
    "DriverCareerAvgGrid",
    "DriverCareerRaces",
    "DriverIsRookie",
    # Constructor Historical Form (Shift-1)
    "ConstructorCareerAvgFinish",
    "ConstructorRecentForm5",
    "ConstructorRecentForm10",
    "ConstructorConsistency5",
    "ConstructorCareerWinRate",
    "ConstructorCareerPodiumRate",
    "ConstructorCareerTop10Rate",
    "ConstructorCareerDNFRate",
    "ConstructorCareerAvgGrid",
    # Circuit Historical Context (Shift-1)
    "DriverCircuitAvgFinish",
    "DriverHasCircuitExperience",
    "ConstructorCircuitAvgFinish",
    # Teammate & Machine Relative
    "TeammateGridDelta",
    # Temporal & Calendar Context
    "SeasonProgress",
    "RacesBeforeEvent",
    "SeasonPhase_Early",
    "SeasonPhase_Late",
    "DriverSeasonsActive",
    # Sprint Weekend Features
    "HasSprint",
    "SprintPosition_Cleaned",
    "SprintPoints_Cleaned",
]

SELECTED_CATEGORICAL_FEATURES = [
    "CanonicalTeam",
    "TeamId",
    "DriverId",
    "EventName",
]

EXCLUDED_OR_REDUNDANT_FEATURES = {
    "DriverRecentForm10": "Redundant with DriverRecentForm5 and DriverCareerAvgFinish (r > 0.92)",
    "DriverRecentGridForm3": "Redundant with GridPosition and DriverCareerAvgGrid (r > 0.94)",
    "DriverCareerAvgQualifying": "High collinearity with DriverCareerAvgGrid (r > 0.95)",
    "DriverCareerWinRate": "Sparse representation captured effectively by DriverCareerPodiumRate",
    "ConstructorRecentForm3": "High volatility; ConstructorRecentForm5 provides smoother representation",
    "ConstructorCircuitStarts": "Redundant with ConstructorHasCircuitExperience and general race counts",
    "ConstructorCircuitBestFinish": "High collinearity with ConstructorCircuitAvgFinish",
    "DriverCircuitBestFinish": "High collinearity with DriverCircuitAvgFinish",
    "DriverCircuitStarts": "Redundant with DriverHasCircuitExperience and DriverCareerRaces",
    "SeasonPhase_Mid": "Collinear with Early + Late (linear combination)",
    "TeammateHeadToHeadPrior": "Low variance early in seasons; TeammateGridDelta provides stronger signal",
    "OriginalGridPosition": "Redundant with GridPosition and StartedFromPitLane",
    "QualifyingPosition_Imputed": "Low variance indicator (4 cases); captured in GridVsQualifying",
    "Q_DeltaToPole_Imputed": "Captured in QualifyingPaceRatio and Q_DeltaToPole",
    "SprintGridPosition_Cleaned": "Collinear with GridPosition and SprintPosition_Cleaned",
}


def compute_feature_correlations(
    df_train: pd.DataFrame,
    features: list[str],
    target_col: str = "FinalPosition",
) -> pd.DataFrame:
    """Compute Pearson linear and Spearman rank correlations with the target."""
    X = df_train[features].select_dtypes(include=[np.number])
    y = df_train[target_col]

    pearson = X.corrwith(y, method="pearson")
    spearman = X.corrwith(y, method="spearman")

    corr_df = (
        pd.DataFrame(
            {
                "Feature": X.columns,
                "Pearson_r": pearson.values,
                "Spearman_rho": spearman.values,
                "Abs_Spearman": spearman.abs().values,
            }
        )
        .sort_values(by="Abs_Spearman", ascending=False)
        .reset_index(drop=True)
    )

    return corr_df


def compute_mutual_information(
    df_train: pd.DataFrame,
    features: list[str],
    target_col: str = "FinalPosition",
    random_state: int = 42,
) -> pd.DataFrame:
    """Calculate non-linear mutual information for regression against the target."""
    X = df_train[features].select_dtypes(include=[np.number]).fillna(0)
    y = df_train[target_col]

    mi = mutual_info_regression(X, y, random_state=random_state)
    mi_df = (
        pd.DataFrame(
            {
                "Feature": X.columns,
                "Mutual_Information": mi,
            }
        )
        .sort_values(by="Mutual_Information", ascending=False)
        .reset_index(drop=True)
    )

    return mi_df


def compute_preliminary_feature_importance(
    df_train: pd.DataFrame,
    features: list[str],
    target_col: str = "FinalPosition",
    random_state: int = 42,
) -> pd.DataFrame:
    """Fit a preliminary Random Forest regressor on training data to screen feature importances."""
    X = df_train[features].select_dtypes(include=[np.number]).fillna(0)
    y = df_train[target_col]

    rf = RandomForestRegressor(
        n_estimators=100, max_depth=8, random_state=random_state, n_jobs=-1
    )
    rf.fit(X, y)

    fi_df = (
        pd.DataFrame(
            {
                "Feature": X.columns,
                "RF_Importance": rf.feature_importances_,
            }
        )
        .sort_values(by="RF_Importance", ascending=False)
        .reset_index(drop=True)
    )

    return fi_df


def build_comprehensive_feature_dictionary() -> pd.DataFrame:
    """Create complete documentation for all features in the engineered dataset."""
    records = [
        # Grid & Qualifying Features
        (
            "GridPosition",
            "Predictor",
            "Pre-Race Grid",
            "float",
            "Official starting grid slot (1–20; pit starts mapped to 20)",
            "Selected",
        ),
        (
            "QualifyingPosition",
            "Predictor",
            "Pre-Race Grid",
            "float",
            "Official qualifying classification rank (1–20)",
            "Selected",
        ),
        (
            "GridVsQualifying",
            "Predictor",
            "Pre-Race Grid",
            "float",
            "GridPosition - QualifyingPosition (positive = penalty drop)",
            "Selected",
        ),
        (
            "QualifyingPaceRatio",
            "Predictor",
            "Pace Metric",
            "float",
            "Q_Best / PoleTime ratio in current event qualifying",
            "Selected",
        ),
        (
            "Q_DeltaToPole",
            "Predictor",
            "Pace Metric",
            "float",
            "Seconds behind pole position lap in current event qualifying",
            "Selected",
        ),
        (
            "StartedFromPitLane",
            "Predictor",
            "Pre-Race Grid",
            "int",
            "Binary flag (1 if car started from pit lane, 0 otherwise)",
            "Selected",
        ),
        (
            "FrontRowStart",
            "Predictor",
            "Pre-Race Grid",
            "int",
            "Binary indicator (1 if starting in P1 or P2)",
            "Selected",
        ),
        (
            "Top5GridStart",
            "Predictor",
            "Pre-Race Grid",
            "int",
            "Binary indicator (1 if starting in P1–P5)",
            "Selected",
        ),
        (
            "Top10GridStart",
            "Predictor",
            "Pre-Race Grid",
            "int",
            "Binary indicator (1 if starting in P1–P10)",
            "Selected",
        ),
        (
            "Q2_Reached",
            "Predictor",
            "Pace Metric",
            "int",
            "Binary indicator (1 if car advanced to Q2 session)",
            "Selected",
        ),
        (
            "Q3_Reached",
            "Predictor",
            "Pace Metric",
            "int",
            "Binary indicator (1 if car advanced to Q3 shootout session)",
            "Selected",
        ),
        # Driver Historical Features (Shift-1)
        (
            "DriverCareerAvgFinish",
            "Predictor",
            "Driver History",
            "float",
            "Cumulative expanding mean finish of driver across races < t",
            "Selected",
        ),
        (
            "DriverRecentForm3",
            "Predictor",
            "Driver History",
            "float",
            "Rolling mean finish over last 3 completed races (shift-1)",
            "Selected",
        ),
        (
            "DriverRecentForm5",
            "Predictor",
            "Driver History",
            "float",
            "Rolling mean finish over last 5 completed races (shift-1)",
            "Selected",
        ),
        (
            "DriverConsistency5",
            "Predictor",
            "Driver History",
            "float",
            "Rolling standard deviation of finish over last 5 races (shift-1)",
            "Selected",
        ),
        (
            "DriverCareerPodiumRate",
            "Predictor",
            "Driver History",
            "float",
            "Cumulative percentage of finishes in P1–P3 across races < t",
            "Selected",
        ),
        (
            "DriverCareerTop10Rate",
            "Predictor",
            "Driver History",
            "float",
            "Cumulative percentage of finishes in P1–P10 across races < t",
            "Selected",
        ),
        (
            "DriverCareerDNFRate",
            "Predictor",
            "Driver History",
            "float",
            "Cumulative percentage of race retirements across races < t",
            "Selected",
        ),
        (
            "DriverCareerAvgGrid",
            "Predictor",
            "Driver History",
            "float",
            "Cumulative expanding mean starting grid slot across races < t",
            "Selected",
        ),
        (
            "DriverCareerRaces",
            "Predictor",
            "Driver Experience",
            "float",
            "Total Grand Prix entries prior to current event t",
            "Selected",
        ),
        (
            "DriverIsRookie",
            "Predictor",
            "Driver Experience",
            "int",
            "Binary indicator (1 if DriverCareerRaces < 5, 0 otherwise)",
            "Selected",
        ),
        # Constructor Historical Features (Shift-1)
        (
            "ConstructorCareerAvgFinish",
            "Predictor",
            "Constructor History",
            "float",
            "Cumulative expanding mean finish of constructor across races < t",
            "Selected",
        ),
        (
            "ConstructorRecentForm5",
            "Predictor",
            "Constructor History",
            "float",
            "Rolling mean finish over last 5 completed races (shift-1)",
            "Selected",
        ),
        (
            "ConstructorRecentForm10",
            "Predictor",
            "Constructor History",
            "float",
            "Rolling mean finish over last 10 completed races (shift-1)",
            "Selected",
        ),
        (
            "ConstructorConsistency5",
            "Predictor",
            "Constructor History",
            "float",
            "Rolling std dev of team finish over last 5 races (shift-1)",
            "Selected",
        ),
        (
            "ConstructorCareerWinRate",
            "Predictor",
            "Constructor History",
            "float",
            "Cumulative percentage of Grand Prix victories across races < t",
            "Selected",
        ),
        (
            "ConstructorCareerPodiumRate",
            "Predictor",
            "Constructor History",
            "float",
            "Cumulative percentage of podium finishes across races < t",
            "Selected",
        ),
        (
            "ConstructorCareerTop10Rate",
            "Predictor",
            "Constructor History",
            "float",
            "Cumulative percentage of points finishes across races < t",
            "Selected",
        ),
        (
            "ConstructorCareerDNFRate",
            "Predictor",
            "Constructor History",
            "float",
            "Cumulative percentage of team DNFs across races < t",
            "Selected",
        ),
        (
            "ConstructorCareerAvgGrid",
            "Predictor",
            "Constructor History",
            "float",
            "Cumulative expanding mean starting grid of team across races < t",
            "Selected",
        ),
        # Circuit Historical Context (Shift-1)
        (
            "DriverCircuitAvgFinish",
            "Predictor",
            "Circuit Context",
            "float",
            "Cumulative mean finish of driver at this specific circuit < t",
            "Selected",
        ),
        (
            "DriverHasCircuitExperience",
            "Predictor",
            "Circuit Context",
            "int",
            "Binary indicator (1 if driver has raced at venue prior to t)",
            "Selected",
        ),
        (
            "ConstructorCircuitAvgFinish",
            "Predictor",
            "Circuit Context",
            "float",
            "Cumulative mean finish of constructor at this circuit < t",
            "Selected",
        ),
        # Teammate Relative Features
        (
            "TeammateGridDelta",
            "Predictor",
            "Teammate Dynamic",
            "float",
            "GridPosition - TeammateGridPosition in current race starting grid",
            "Selected",
        ),
        # Temporal & Calendar Features
        (
            "SeasonProgress",
            "Predictor",
            "Temporal",
            "float",
            "Round / TotalRoundsInSeason (0.04 to 1.0)",
            "Selected",
        ),
        (
            "RacesBeforeEvent",
            "Predictor",
            "Temporal",
            "int",
            "Number of rounds completed in the current championship season",
            "Selected",
        ),
        (
            "SeasonPhase_Early",
            "Predictor",
            "Temporal",
            "int",
            "Binary indicator (1 if Round <= 6)",
            "Selected",
        ),
        (
            "SeasonPhase_Late",
            "Predictor",
            "Temporal",
            "int",
            "Binary indicator (1 if Round > 16)",
            "Selected",
        ),
        (
            "DriverSeasonsActive",
            "Predictor",
            "Driver Experience",
            "int",
            "Number of distinct championship seasons active prior to current",
            "Selected",
        ),
        # Sprint Features
        (
            "HasSprint",
            "Predictor",
            "Sprint Context",
            "int",
            "Binary indicator (1 if event format contains sprint race)",
            "Selected",
        ),
        (
            "SprintPosition_Cleaned",
            "Predictor",
            "Sprint Context",
            "float",
            "Finishing position in sprint race (0 if non-sprint event)",
            "Selected",
        ),
        (
            "SprintPoints_Cleaned",
            "Predictor",
            "Sprint Context",
            "float",
            "Points earned in sprint race (0 if non-sprint event)",
            "Selected",
        ),
        # Target Variable
        (
            "FinalPosition",
            "Target",
            "Target",
            "float",
            "Official final Grand Prix finishing position (1–20). Target variable.",
            "Target Variable",
        ),
        # Excluded / Redundant Features
        (
            "DriverRecentForm10",
            "Excluded",
            "Driver History",
            "float",
            "Rolling mean finish over last 10 races (shift-1)",
            "Excluded (Redundant with Form5 & Career)",
        ),
        (
            "DriverRecentGridForm3",
            "Excluded",
            "Driver History",
            "float",
            "Rolling mean grid over last 3 races (shift-1)",
            "Excluded (Redundant with GridPosition)",
        ),
        (
            "DriverCareerAvgQualifying",
            "Excluded",
            "Driver History",
            "float",
            "Cumulative mean qualifying rank across races < t",
            "Excluded (High Collinearity with AvgGrid)",
        ),
        (
            "DriverCareerWinRate",
            "Excluded",
            "Driver History",
            "float",
            "Cumulative win percentage across races < t",
            "Excluded (Sparse; captured by PodiumRate)",
        ),
        (
            "ConstructorRecentForm3",
            "Excluded",
            "Constructor History",
            "float",
            "Rolling mean finish over last 3 races (shift-1)",
            "Excluded (High noise; Form5 preferred)",
        ),
        (
            "ConstructorCircuitStarts",
            "Excluded",
            "Circuit Context",
            "float",
            "Prior constructor appearances at this venue",
            "Excluded (Redundant with Experience flag)",
        ),
        (
            "ConstructorCircuitBestFinish",
            "Excluded",
            "Circuit Context",
            "float",
            "Best historical team finish at this circuit < t",
            "Excluded (Collinear with AvgFinish)",
        ),
        (
            "DriverCircuitBestFinish",
            "Excluded",
            "Circuit Context",
            "float",
            "Best historical driver finish at this circuit < t",
            "Excluded (Collinear with AvgFinish)",
        ),
        (
            "DriverCircuitStarts",
            "Excluded",
            "Circuit Context",
            "float",
            "Prior driver starts at this venue",
            "Excluded (Redundant with Experience flag)",
        ),
        (
            "SeasonPhase_Mid",
            "Excluded",
            "Temporal",
            "int",
            "Binary indicator (1 if 6 < Round <= 16)",
            "Excluded (Linear combination of Early/Late)",
        ),
        (
            "TeammateHeadToHeadPrior",
            "Excluded",
            "Teammate Dynamic",
            "float",
            "Prior head-to-head win rate vs teammate in season",
            "Excluded (Low variance early in season)",
        ),
    ]

    df_dict = pd.DataFrame(
        records,
        columns=[
            "FeatureName",
            "Category",
            "SubCategory",
            "DataType",
            "Description",
            "SelectionStatus",
        ],
    )
    return df_dict
