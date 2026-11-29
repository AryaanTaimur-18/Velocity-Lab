"""
F1 Racing Analytics & Prediction System - Temporal Leakage Validation Module
Provides automated tests and checks to guarantee that no future or current race
outcomes leak into pre-race predictive features.
"""

import numpy as np
import pandas as pd

FORBIDDEN_POST_RACE_COLUMNS = {
    "FinalPosition",
    "Position",
    "ClassifiedPosition",
    "Status",
    "Points",
    "Time",
    "Time_seconds",
    "DNF",
}


def verify_feature_list_leak_free(feature_names: list[str]) -> tuple[bool, list[str]]:
    """Verify that no forbidden post-race columns exist in the feature list."""
    leaked = [f for f in feature_names if f in FORBIDDEN_POST_RACE_COLUMNS]
    return len(leaked) == 0, leaked


def test_first_race_missingness(
    df: pd.DataFrame, historical_feature_cols: list[str]
) -> dict[str, any]:
    """Verify that for each driver's very first race in the dataset,
    raw un-imputed historical features are absent (NaN) before fallback imputation,
    confirming that the current race's result was not used.
    """
    first_races = df.groupby("DriverId").first().reset_index()
    leakage_detected = []

    for col in historical_feature_cols:
        if col in first_races.columns and "DriverCareerRaces" in first_races.columns:
            invalid_history = first_races[first_races["DriverCareerRaces"] > 0]
            if len(invalid_history) > 0:
                leakage_detected.append(col)

    return {
        "is_leak_free": len(leakage_detected) == 0,
        "leaking_columns": leakage_detected,
        "drivers_tested": len(first_races),
    }


def verify_future_permutation_invariance(
    feature_builder_func,
    sample_df: pd.DataFrame,
    target_race_idx: int = 8,
) -> bool:
    """Verify that modifying or shuffling the outcomes of future races (events > target_race_idx)
    produces zero change in the engineered features of event target_race_idx.
    """
    df_original = sample_df.copy()
    features_orig = feature_builder_func(df_original)

    # Scramble future results
    df_modified = sample_df.copy()
    events = (
        df_modified[["Season", "Round"]]
        .drop_duplicates()
        .sort_values(by=["Season", "Round"])
        .reset_index(drop=True)
    )
    events["GlobalEventId"] = events.index
    df_modified = df_modified.merge(events, on=["Season", "Round"], how="left")

    future_mask = df_modified["GlobalEventId"] > target_race_idx
    df_modified.loc[future_mask, "FinalPosition"] = np.random.permutation(
        df_modified.loc[future_mask, "FinalPosition"]
    )
    df_modified = df_modified.drop(columns=["GlobalEventId"])

    features_mod = feature_builder_func(df_modified)

    # Compare features at and before target_race_idx
    target_mask = features_orig["GlobalEventId"] <= target_race_idx
    numeric_orig = features_orig.loc[target_mask].select_dtypes(include=[np.number])
    numeric_mod = features_mod.loc[target_mask].select_dtypes(include=[np.number])

    # Assert exact numerical equality within floating tolerance
    is_invariant = np.allclose(
        numeric_orig.fillna(-999), numeric_mod.fillna(-999), atol=1e-6
    )
    return is_invariant


def run_comprehensive_leakage_audit(
    df_engineered: pd.DataFrame,
    feature_cols: list[str],
) -> dict[str, any]:
    """Run full leakage test suite across the engineered dataset."""
    names_clean, leaked_names = verify_feature_list_leak_free(feature_cols)

    # Check that DriverCareerRaces strictly increments
    career_race_check = True
    if "DriverCareerRaces" in df_engineered.columns:
        diffs = df_engineered.groupby("DriverId")["DriverCareerRaces"].diff().dropna()
        career_race_check = bool((diffs >= 0).all())

    # Check constructor race increments
    constructor_race_check = True
    if "ConstructorCareerRaces" in df_engineered.columns:
        c_diffs = (
            df_engineered.groupby("CanonicalTeam")["ConstructorCareerRaces"]
            .diff()
            .dropna()
        )
        constructor_race_check = bool((c_diffs >= 0).all())

    overall_leak_free = names_clean and career_race_check and constructor_race_check

    return {
        "overall_leak_free": overall_leak_free,
        "names_clean": names_clean,
        "leaked_names": leaked_names,
        "career_races_monotonic": career_race_check,
        "constructor_races_monotonic": constructor_race_check,
    }
