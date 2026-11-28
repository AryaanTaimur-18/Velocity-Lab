"""
F1 Racing Analytics & Prediction System - Preprocessing Module
Transforms raw F1 datasets into clean, consistent, leakage-free datasets.
Includes data cleaning, categorical standardization, pre-race feature derivation,
chronological splitting, and Scikit-learn ColumnTransformer pipelines.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from src.data_validation import (
    run_full_validation_suite,
    validate_no_leakage,
    validate_temporal_split,
)

CANONICAL_TEAM_MAPPING = {
    "Ferrari": "Ferrari",
    "Mercedes": "Mercedes",
    "Red Bull": "Red Bull Racing",
    "Red Bull Racing": "Red Bull Racing",
    "McLaren": "McLaren",
    "Williams": "Williams",
    "Haas F1 Team": "Haas F1 Team",
    "Renault": "Alpine",
    "Alpine": "Alpine",
    "Alpine F1 Team": "Alpine",
    "Toro Rosso": "RB",
    "AlphaTauri": "RB",
    "RB F1 Team": "RB",
    "Force India": "Aston Martin",
    "Racing Point": "Aston Martin",
    "Aston Martin": "Aston Martin",
    "Sauber": "Sauber",
    "Alfa Romeo": "Sauber",
    "Alfa Romeo Racing": "Sauber",
}

NUMERICAL_PRE_RACE_FEATURES = [
    "GridPosition",
    "QualifyingPosition",
    "StartedFromPitLane",
    "QualifyingPosition_Imputed",
    "Q2_Reached",
    "Q3_Reached",
    "Q_DeltaToPole",
    "HasSprint",
    "SprintPosition_Cleaned",
    "SprintPoints_Cleaned",
]

CATEGORICAL_PRE_RACE_FEATURES = [
    "CanonicalTeam",
    "TeamId",
    "DriverId",
    "EventName",
]


def clean_raw_data(
    raw_df: pd.DataFrame,
    schedules_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Clean and standardize the raw F1 master dataset.

    Args:
        raw_df: Raw DataFrame containing 2018-2025 records.
        schedules_df: Optional DataFrame with event schedule dates and locations.

    Returns:
        Cleaned and enriched DataFrame.
    """
    df = raw_df.copy()

    # 1. Target availability flag
    # Exactly 2 DNS non-starters exist: Mazepin 2021 Abu Dhabi, Schumacher 2022 Saudi Arabia
    df["IsTargetAvailable"] = df["FinalPosition"].notna() & (
        df["Status"] != "Did not start"
    )

    # 2. Canonical constructor mapping
    df["CanonicalTeam"] = (
        df["TeamName"].map(CANONICAL_TEAM_MAPPING).fillna(df["TeamName"])
    )

    # 3. Clean string columns
    for str_col in [
        "FullName",
        "Abbreviation",
        "TeamName",
        "EventName",
        "DriverId",
        "TeamId",
    ]:
        if str_col in df.columns:
            df[str_col] = df[str_col].astype(str).str.strip()

    # 4. Starting Grid handling (preserve original, flag pit lane starts)
    df["OriginalGridPosition"] = df["GridPosition"]
    df["StartedFromPitLane"] = (df["GridPosition"] == 0.0).astype(int)
    df["GridPosition_Imputed"] = df["GridPosition"].isna().astype(int)

    # In F1 regulations, pit-lane starts (grid=0) start behind all grid cars (effective pos 20)
    df["GridPosition"] = df["GridPosition"].fillna(20.0)
    df.loc[df["GridPosition"] == 0.0, "GridPosition"] = 20.0

    # 5. Qualifying Position handling (4 cases where driver did not set time in qualifying)
    df["QualifyingPosition_Imputed"] = df["QualifyingPosition"].isna().astype(int)
    # Impute missing qualifying with grid position if > 0 else 20.0
    imputed_qual = df["GridPosition"].clip(lower=1.0, upper=20.0)
    df["QualifyingPosition"] = df["QualifyingPosition"].fillna(imputed_qual)

    # 6. Qualifying Lap Times & Delta to Pole
    # Q1, Q2, Q3 best lap times in seconds
    for q_col in ["Q1", "Q2", "Q3"]:
        df[q_col] = pd.to_numeric(df[q_col], errors="coerce")

    df["Q2_Reached"] = df["Q2"].notna().astype(int)
    df["Q3_Reached"] = df["Q3"].notna().astype(int)

    # Compute best qualifying time per driver across sessions
    df["Q_Best"] = df[["Q1", "Q2", "Q3"]].min(axis=1)

    # Compute pole time per (Season, Round)
    pole_times = df.groupby(["Season", "Round"])["Q_Best"].transform("min")
    df["Q_DeltaToPole"] = df["Q_Best"] - pole_times

    # For drivers who set no qualifying lap time (NaN Q_Best), impute with session max delta + 0.5s
    max_deltas = df.groupby(["Season", "Round"])["Q_DeltaToPole"].transform("max")
    df["Q_DeltaToPole_Imputed"] = df["Q_DeltaToPole"].isna().astype(int)
    df["Q_DeltaToPole"] = df["Q_DeltaToPole"].fillna(max_deltas + 0.50).fillna(3.50)

    # 7. Sprint features
    sprint_formats = {"sprint", "sprint_qualifying", "sprint_shootout"}
    df["HasSprint"] = df["EventFormat"].isin(sprint_formats).astype(int)

    # Fill sprint columns for non-sprint events cleanly
    df["SprintPosition_Cleaned"] = pd.to_numeric(
        df["SprintPosition"], errors="coerce"
    ).fillna(0.0)
    df["SprintPoints_Cleaned"] = pd.to_numeric(
        df["SprintPoints"], errors="coerce"
    ).fillna(0.0)
    df["SprintGridPosition_Cleaned"] = pd.to_numeric(
        df["SprintGridPosition"], errors="coerce"
    ).fillna(0.0)

    # 8. Enrich with Schedule information if available
    if schedules_df is not None:
        sched_cols = ["Season", "Round", "EventDate", "Country", "Location"]
        available_sched_cols = [c for c in sched_cols if c in schedules_df.columns]
        if "Season" in available_sched_cols and "Round" in available_sched_cols:
            df = df.merge(
                schedules_df[available_sched_cols],
                on=["Season", "Round"],
                how="left",
            )

    # 9. Ensure proper types
    df["Season"] = df["Season"].astype(int)
    df["Round"] = df["Round"].astype(int)
    df["DriverNumber"] = (
        pd.to_numeric(df["DriverNumber"], errors="coerce").fillna(0).astype(int)
    )
    df["FinalPosition"] = pd.to_numeric(df["FinalPosition"], errors="coerce")
    df["GridPosition"] = df["GridPosition"].astype(float)
    df["QualifyingPosition"] = df["QualifyingPosition"].astype(float)
    df["DNF"] = df["DNF"].astype(bool)

    # Sort deterministically
    df = df.sort_values(by=["Season", "Round", "GridPosition", "DriverId"]).reset_index(
        drop=True
    )
    return df


def chronological_split(
    df: pd.DataFrame,
    target_available_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Partition dataset chronologically into Train (2018-2023), Validation (2024), and Test (2025).

    Args:
        df: Cleaned F1 DataFrame.
        target_available_only: If True, exclude non-starters (IsTargetAvailable=False).

    Returns:
        train_df, val_df, test_df
    """
    subset = df[df["IsTargetAvailable"] == True] if target_available_only else df

    train_df = (
        subset[subset["Season"].between(2018, 2023)].copy().reset_index(drop=True)
    )
    val_df = subset[subset["Season"] == 2024].copy().reset_index(drop=True)
    test_df = subset[subset["Season"] == 2025].copy().reset_index(drop=True)

    validation_result = validate_temporal_split(train_df, val_df, test_df)
    if not validation_result["is_valid"]:
        raise ValueError(f"Temporal split validation failed: {validation_result}")

    return train_df, val_df, test_df


def get_preprocessor_pipeline(
    numerical_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    use_robust_scaler: bool = False,
) -> ColumnTransformer:
    """Build a Scikit-learn ColumnTransformer pipeline for pre-race features.

    Learns imputation and scaling strictly from training data.
    """
    if numerical_features is None:
        numerical_features = NUMERICAL_PRE_RACE_FEATURES
    if categorical_features is None:
        categorical_features = CATEGORICAL_PRE_RACE_FEATURES

    # Validate that no post-race leakage exists in features
    leak_num, leaks_in_num = validate_no_leakage(numerical_features)
    leak_cat, leaks_in_cat = validate_no_leakage(categorical_features)
    if not (leak_num and leak_cat):
        raise ValueError(
            f"Data leakage detected in features: {leaks_in_num + leaks_in_cat}"
        )

    scaler = RobustScaler() if use_robust_scaler else StandardScaler()

    num_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler),
        ]
    )

    cat_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numerical_features),
            ("cat", cat_pipeline, categorical_features),
        ],
        remainder="drop",
    )
    return preprocessor


def create_data_dictionary() -> pd.DataFrame:
    """Create comprehensive data dictionary for cleaned and processed datasets."""
    data = [
        # Identifiers & Context
        ("Season", "int", "Context", "Championship season year (2018-2025)", "No"),
        (
            "Round",
            "int",
            "Context",
            "Grand Prix round number within the season (1-24)",
            "No",
        ),
        (
            "EventName",
            "str",
            "Context",
            "Official name of the Grand Prix event",
            "Yes (Categorical)",
        ),
        (
            "EventFormat",
            "str",
            "Context",
            "Event format (conventional, sprint, sprint_shootout, sprint_qualifying)",
            "No",
        ),
        (
            "EventDate",
            "str/date",
            "Context",
            "Date on which the race event occurred",
            "No",
        ),
        ("Country", "str", "Context", "Host country of the Grand Prix", "No"),
        ("Location", "str", "Context", "City or circuit location", "No"),
        (
            "DriverNumber",
            "int",
            "Context",
            "Permanent or assigned driver racing number",
            "No",
        ),
        (
            "DriverId",
            "str",
            "Identifier",
            "Unique stable identifier for driver (e.g. max_verstappen)",
            "Yes (Categorical)",
        ),
        (
            "Abbreviation",
            "str",
            "Identifier",
            "3-letter official driver abbreviation (e.g. VER)",
            "No",
        ),
        ("FullName", "str", "Context", "Full name of the driver", "No"),
        (
            "TeamId",
            "str",
            "Identifier",
            "Unique constructor identifier (e.g. red_bull, ferrari)",
            "Yes (Categorical)",
        ),
        (
            "TeamName",
            "str",
            "Context",
            "Historical team entrant name preserved from official session",
            "No",
        ),
        (
            "CanonicalTeam",
            "str",
            "Context",
            "Standardized constructor lineage entity across seasons",
            "Yes (Categorical)",
        ),
        # Pre-Race Grid & Qualifying Features
        (
            "GridPosition",
            "float",
            "Predictor",
            "Official starting grid position (1-20; pit lane starts mapped to 20)",
            "Yes (Numerical)",
        ),
        (
            "OriginalGridPosition",
            "float",
            "Context",
            "Raw starting grid position (0 indicates pit lane start)",
            "No",
        ),
        (
            "StartedFromPitLane",
            "int",
            "Predictor",
            "Binary indicator (1 if car started from pit lane, 0 otherwise)",
            "Yes (Numerical)",
        ),
        (
            "GridPosition_Imputed",
            "int",
            "Indicator",
            "Binary indicator (1 if grid position was imputed for DNS)",
            "No",
        ),
        (
            "QualifyingPosition",
            "float",
            "Predictor",
            "Official qualifying position result (1-20)",
            "Yes (Numerical)",
        ),
        (
            "QualifyingPosition_Imputed",
            "int",
            "Predictor",
            "Binary indicator (1 if qualifying position was imputed)",
            "Yes (Numerical)",
        ),
        ("Q1", "float", "Context", "Fastest lap time in Q1 session (seconds)", "No"),
        ("Q2", "float", "Context", "Fastest lap time in Q2 session (seconds)", "No"),
        ("Q3", "float", "Context", "Fastest lap time in Q3 session (seconds)", "No"),
        (
            "Q_Best",
            "float",
            "Context",
            "Overall fastest qualifying lap time set by driver (seconds)",
            "No",
        ),
        (
            "Q_DeltaToPole",
            "float",
            "Predictor",
            "Delta between driver best qualifying time and pole position (seconds)",
            "Yes (Numerical)",
        ),
        (
            "Q_DeltaToPole_Imputed",
            "int",
            "Indicator",
            "Binary indicator (1 if delta to pole was imputed)",
            "No",
        ),
        (
            "Q2_Reached",
            "int",
            "Predictor",
            "Binary indicator (1 if driver progressed to Q2, 0 otherwise)",
            "Yes (Numerical)",
        ),
        (
            "Q3_Reached",
            "int",
            "Predictor",
            "Binary indicator (1 if driver progressed to Q3, 0 otherwise)",
            "Yes (Numerical)",
        ),
        # Sprint Features
        (
            "HasSprint",
            "int",
            "Predictor",
            "Binary indicator (1 if event format includes a sprint race, 0 otherwise)",
            "Yes (Numerical)",
        ),
        (
            "SprintPosition_Cleaned",
            "float",
            "Predictor",
            "Finishing position in the sprint race (0 if no sprint)",
            "Yes (Numerical)",
        ),
        (
            "SprintPoints_Cleaned",
            "float",
            "Predictor",
            "Championship points scored in sprint race (0 if no sprint)",
            "Yes (Numerical)",
        ),
        (
            "SprintGridPosition_Cleaned",
            "float",
            "Predictor",
            "Starting grid position for sprint race (0 if no sprint)",
            "No",
        ),
        # Target & Race Outcomes (Post-Race - Strictly Excluded from Inputs)
        (
            "FinalPosition",
            "float",
            "Target",
            "Official Grand Prix finishing position (1-20). Prediction target.",
            "Target Variable",
        ),
        (
            "IsTargetAvailable",
            "bool",
            "Metadata",
            "Target availability flag (False for 2 non-starters with DNS)",
            "No",
        ),
        (
            "Position",
            "float",
            "Post-Race",
            "Raw race position (contains NaN for non-starters)",
            "No (Leakage)",
        ),
        (
            "ClassifiedPosition",
            "str",
            "Post-Race",
            "Official FIA classified position string or retirement status",
            "No (Leakage)",
        ),
        (
            "Status",
            "str",
            "Post-Race",
            "Official race outcome status (e.g. Finished, Collision, Engine)",
            "No (Leakage)",
        ),
        (
            "Points",
            "float",
            "Post-Race",
            "Grand Prix championship points awarded for this race",
            "No (Leakage)",
        ),
        ("Time", "str", "Post-Race", "Total race time delta or string", "No (Leakage)"),
        (
            "Time_seconds",
            "float",
            "Post-Race",
            "Total race time in seconds (for winner and lead-lap cars)",
            "No (Leakage)",
        ),
        (
            "DNF",
            "bool",
            "Analysis",
            "Binary indicator (True if car did not finish race). Analysis only.",
            "No (Leakage)",
        ),
    ]

    df_dict = pd.DataFrame(
        data,
        columns=["ColumnName", "DataType", "Category", "Description", "ModelUsage"],
    )
    return df_dict


def run_pipeline(
    raw_path: str | Path = "data/raw/f1_historical_data_2018_2025.csv",
    interim_dir: str | Path = "data/interim",
    processed_dir: str | Path = "data/processed",
) -> dict[str, any]:
    """Execute full data cleaning, validation, splitting, and export pipeline."""
    interim_path = Path(interim_dir)
    processed_path = Path(processed_dir)
    interim_path.mkdir(parents=True, exist_ok=True)
    processed_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw data from {raw_path}...")
    raw_df = pd.read_csv(raw_path)

    # Load schedule if available
    sched_file = Path("data/raw/event_schedules_2018_2025.csv")
    schedules_df = pd.read_csv(sched_file) if sched_file.exists() else None

    print("Cleaning and standardizing data...")
    cleaned_df = clean_raw_data(raw_df, schedules_df=schedules_df)

    print("Running validation suite...")
    val_report = run_full_validation_suite(cleaned_df)
    print(f"Validation passed: {val_report['overall_valid']}")

    # Export intermediate cleaned data
    interim_file = interim_path / "cleaned_f1_data.csv"
    cleaned_df.to_csv(interim_file, index=False)
    print(f"Exported interim cleaned data to {interim_file} ({len(cleaned_df)} rows)")

    # Chronological partition
    print(
        "Partitioning datasets chronologically (Train: 2018-2023, Val: 2024, Test: 2025)..."
    )
    train_df, val_df, test_df = chronological_split(
        cleaned_df, target_available_only=False
    )

    # Fit preprocessor on TRAIN only to demonstrate leakage-free fitting
    print("Fitting preprocessor pipeline on TRAIN split only...")
    preprocessor = get_preprocessor_pipeline()
    train_for_fit = train_df[train_df["IsTargetAvailable"] == True]
    preprocessor.fit(train_for_fit)

    # Export processed splits
    train_file = processed_path / "train.csv"
    val_file = processed_path / "val.csv"
    test_file = processed_path / "test.csv"

    train_df.to_csv(train_file, index=False)
    val_df.to_csv(val_file, index=False)
    test_df.to_csv(test_file, index=False)

    print(f"Exported Train: {len(train_df)} rows to {train_file}")
    print(f"Exported Val:   {len(val_df)} rows to {val_file}")
    print(f"Exported Test:  {len(test_df)} rows to {test_file}")

    # Generate and export data dictionary
    data_dict = create_data_dictionary()
    dict_file = processed_path / "data_dictionary.csv"
    data_dict.to_csv(dict_file, index=False)
    print(f"Exported data dictionary to {dict_file}")

    return {
        "cleaned_rows": len(cleaned_df),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "validation_report": val_report,
        "data_dict_rows": len(data_dict),
    }


if __name__ == "__main__":
    run_pipeline()
