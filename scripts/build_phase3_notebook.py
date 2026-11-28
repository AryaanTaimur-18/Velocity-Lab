"""
Script to generate and execute notebooks/03_Data_Cleaning_Preprocessing.ipynb.
Covers all 16 required sections with code, markdown, and visual outputs.
"""

from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build_notebook():
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.14.6"},
    }

    cells = []

    # 1. Title and Description
    cells.append(
        new_markdown_cell("""# Phase 3: Data Cleaning, Preprocessing & Temporal Validation
**F1 Racing Analytics & Prediction System**  
**Role:** Syed Burhan Hussain Shah (25-2518) & Aryaan Taimur Saeed (25k-2540), Data Science Undergrads  
**Objective:** Transform raw Formula 1 datasets (2018–2025) into clean, standardized, leakage-free, and validated modeling datasets for Grand Prix finishing position prediction.

---

### Key Specifications:
- **Prediction Objective:** Predict official Grand Prix finishing position (`FinalPosition`, 1–20) using only pre-race information.
- **Dataset Scope:** 2018–2025 (8 seasons, 171 Grands Prix, 3,418 driver entries).
- **Partition Strategy:**
  - **Train:** 2018–2023 (2,460 records, 123 events)
  - **Validation:** 2024 (479 records, 24 events)
  - **Test:** 2025 (479 records, 24 events, held untouched)
- **Strict Leakage Prevention:** No post-race outcomes (`Time`, `Points`, `Status`, `ClassifiedPosition`, `DNF`) or in-race dynamics used as predictive features.
""")
    )

    # 2. Executive Summary
    cells.append(
        new_markdown_cell("""## 2. Executive Summary

This notebook executes an end-to-end data preparation pipeline:
1. **Raw Data Audit:** Inspects structure, types, and schema across 3,418 records.
2. **Missing Value Resolution:** Classifies missingness into structural (sprints, Q2/Q3 eliminations), racing incidents (crashes preventing qualifying participation), and non-starters (DNS).
3. **Categorical Standardization:** Harmonizes 19 historical team entrant names into 10 canonical constructor lineages while preserving historical integrity and FastF1 `TeamId`.
4. **Target Integrity:** Validates `FinalPosition` (1.0 to 20.0). Isolates 2 non-starters (Mazepin 2021 Abu Dhabi, Schumacher 2022 Saudi Arabia) via `IsTargetAvailable = False`.
5. **Leakage-Free Preprocessing:** Constructs Scikit-learn `ColumnTransformer` pipelines fit strictly on the 2018–2023 training partition.
6. **Chronological Splitting & Export:** Produces validated train, validation, test, interim, and data dictionary artifacts.
""")
    )

    # 3. Environment Setup and Library Imports
    cells.append(new_markdown_cell("## 3. Environment Setup and Library Imports"))
    cells.append(
        new_code_cell("""import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Set plot styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11

# Add project root to sys.path
PROJECT_ROOT = Path('.').resolve().parent if Path('.').resolve().name == 'notebooks' else Path('.').resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_validation import (
    validate_schema,
    validate_no_unexpected_duplicates,
    validate_target_variable,
    validate_grid_positions,
    validate_qualifying_positions,
    validate_temporal_split,
    validate_no_leakage,
    run_full_validation_suite,
)
from src.preprocessing import (
    clean_raw_data,
    chronological_split,
    get_preprocessor_pipeline,
    create_data_dictionary,
    CANONICAL_TEAM_MAPPING,
    NUMERICAL_PRE_RACE_FEATURES,
    CATEGORICAL_PRE_RACE_FEATURES,
)

print(f"Working Directory: {Path.cwd()}")
print(f"Project Root: {PROJECT_ROOT}")
""")
    )

    # 4. Raw Dataset Audit
    cells.append(
        new_markdown_cell("""## 4. Raw Dataset Audit

We inspect the master raw dataset `data/raw/f1_historical_data_2018_2025.csv` and associated session tables collected during Phase 2.
""")
    )
    cells.append(
        new_code_cell("""raw_path = PROJECT_ROOT / 'data' / 'raw' / 'f1_historical_data_2018_2025.csv'
df_raw = pd.read_csv(raw_path)

print("=== RAW DATASET OVERVIEW ===")
print(f"Total Rows:    {df_raw.shape[0]:,}")
print(f"Total Columns: {df_raw.shape[1]}")
print(f"Memory Usage:  {df_raw.memory_usage(deep=True).sum() / (1024 * 1024):.2f} MB")
print(f"Seasons:       {sorted(df_raw['Season'].unique().tolist())}")
print(f"Unique Events: {df_raw[['Season', 'Round']].drop_duplicates().shape[0]}")
print(f"Unique Drivers:{df_raw['DriverId'].nunique()}")
print(f"Unique Teams:  {df_raw['TeamName'].nunique()}")

print("\\nSample Records:")
display(df_raw[['Season', 'Round', 'EventName', 'Abbreviation', 'TeamName', 'GridPosition', 'FinalPosition', 'Status']].head())
""")
    )

    cells.append(
        new_code_cell("""# Season-wise record counts and events
season_audit = df_raw.groupby('Season').agg(
    Events=('Round', 'nunique'),
    DriverEntries=('DriverId', 'count'),
    UniqueDrivers=('DriverId', 'nunique'),
    DNFs=('DNF', lambda x: (x == True).sum())
).reset_index()

season_audit['DNF_Rate_%'] = (season_audit['DNFs'] / season_audit['DriverEntries'] * 100).round(1)
display(season_audit)
""")
    )

    # 5. Missing-Value Investigation
    cells.append(
        new_markdown_cell("""## 5. Missing-Value Investigation

Missing values in Formula 1 datasets reflect real-world structural regulations, session progressions, and race operational occurrences.
We distinguish between:
1. **Structural Missingness:**
   - Sprint columns (`SprintPosition`, `SprintPoints`): Only 24 sprint events exist between 2021–2025 (480 entries); the remaining 2,938 entries correspond to standard format events.
   - Elimination in Qualifying (`Q2`, `Q3`): Drivers eliminated in Q1 have NaN in Q2 and Q3 by regulation.
   - Race Delta Time (`Time`, `Time_seconds`): Only the winner and unlapped lead-lap finishers receive a delta; retired and lapped cars do not.
2. **Missingness by Non-Participation / Incidents:**
   - 4 drivers with missing `QualifyingPosition` crashed or had mechanical failure prior to qualifying (Albon & Giovinazzi China 2019, Schumacher Monaco 2021, Bortoleto Brazil 2025).
   - 2 non-starters (`FinalPosition` is NaN): Mazepin (2021 Abu Dhabi, illness) and Schumacher (2022 Saudi Arabia, crash in qualifying with car withdrawn).
""")
    )
    cells.append(
        new_code_cell("""null_counts = df_raw.isnull().sum()
null_pct = (null_counts / len(df_raw) * 100).round(2)
missing_summary = pd.DataFrame({
    'Missing_Count': null_counts[null_counts > 0],
    'Missing_Percentage_%': null_pct[null_counts > 0]
}).sort_values('Missing_Count', ascending=False)

print("=== MISSING VALUE SUMMARY ===")
display(missing_summary)

# Plot missing values
plt.figure(figsize=(10, 5))
sns.barplot(x=missing_summary.index, y=missing_summary['Missing_Percentage_%'], palette='viridis')
plt.xticks(rotation=45, ha='right')
plt.title('Missing Value Percentage by Column in Raw F1 Data (2018–2025)', fontsize=13, weight='bold')
plt.ylabel('Percentage Missing (%)')
plt.tight_layout()
plt.show()
""")
    )

    # 6. Duplicate and Integrity Analysis
    cells.append(
        new_markdown_cell("""## 6. Duplicate and Integrity Analysis

We verify whether any driver has duplicate entries in a single race, and ensure every `(Season, Round, DriverId)` tuple is strictly unique.
""")
    )
    cells.append(
        new_code_cell("""is_dup_free, dup_count = validate_no_unexpected_duplicates(df_raw, ['Season', 'Round', 'DriverId'])
print(f"Strict Duplicate Driver-Race Entries: {dup_count} (Pass: {is_dup_free})")

# Check event counts across seasons
events_per_season = df_raw.groupby('Season')['Round'].nunique()
print("\\nEvents per Season:")
print(events_per_season)
""")
    )

    # 7. Data Type Standardization
    cells.append(
        new_markdown_cell("""## 7. Data Type Standardization

We standardize data types across all columns:
- Numerical features: `float64` / `int64`
- Identifiers: clean `str`
- Flags: `int64` / `bool`
""")
    )
    cells.append(
        new_code_cell("""# Inspect dtypes before standardization
print("Raw Data Types Sample:")
print(df_raw[['Season', 'Round', 'DriverNumber', 'GridPosition', 'FinalPosition', 'Points', 'DNF', 'Q1']].dtypes)
""")
    )

    # 8. Categorical Data Standardization
    cells.append(
        new_markdown_cell("""## 8. Categorical Data Standardization

Formula 1 teams experience frequent rebranding, title sponsorships, and acquisitions.
We harmonize historical team entrant names into **Canonical Constructor Lineages** while strictly preserving the original historical `TeamName` and FastF1 `TeamId`.
""")
    )
    cells.append(
        new_code_cell("""mapping_df = pd.DataFrame(
    list(CANONICAL_TEAM_MAPPING.items()),
    columns=['Historical Team Name', 'Canonical Lineage']
).drop_duplicates().sort_values('Canonical Lineage')

print("=== CONSTRUCTOR STANDARDIZATION MAPPING TABLE ===")
display(mapping_df)
""")
    )

    cells.append(
        new_code_cell("""# Clean raw data using our preprocessing module
sched_path = PROJECT_ROOT / 'data' / 'raw' / 'event_schedules_2018_2025.csv'
df_sched = pd.read_csv(sched_path) if sched_path.exists() else None

df_cleaned = clean_raw_data(df_raw, schedules_df=df_sched)
print(f"Cleaned Dataset Shape: {df_cleaned.shape}")
print("\\nCanonical Team Distribution:")
print(df_cleaned['CanonicalTeam'].value_counts())
""")
    )

    # 9. Outlier Detection and Racing Event Investigation
    cells.append(
        new_markdown_cell("""## 9. Outlier Detection and Racing Event Investigation

Formula 1 results naturally feature high-variance racing events:
- High grid drops or comebacks (e.g. Sergio Perez Sakhir 2020: P18 on Lap 1 to P1 finish; Pierre Gasly Monza 2020: P10 to P1; Esteban Ocon Hungary 2021: P8 to P1).
- Front-row retirements due to early collisions or power-unit failures (e.g. Verstappen/Hamilton Monza 2021, Monaco 2024 Lap 1 crash).

We inspect the difference between `GridPosition` and `FinalPosition` (`PositionDelta = GridPosition - FinalPosition`).
""")
    )
    cells.append(
        new_code_cell("""valid_classified = df_cleaned[df_cleaned['IsTargetAvailable'] == True].copy()
valid_classified['PositionDelta'] = valid_classified['GridPosition'] - valid_classified['FinalPosition']

plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
sns.histplot(valid_classified['PositionDelta'], bins=35, kde=True, color='royalblue')
plt.title('Distribution of Position Delta (Grid - Finish)', weight='bold')
plt.xlabel('Positions Gained (+) / Lost (-)')
plt.ylabel('Frequency')

plt.subplot(1, 2, 2)
sns.boxplot(x=valid_classified['CanonicalTeam'], y=valid_classified['PositionDelta'], palette='Set2')
plt.xticks(rotation=45, ha='right')
plt.title('Position Delta by Constructor Lineage', weight='bold')
plt.ylabel('Position Delta')

plt.tight_layout()
plt.show()

# Top 5 greatest position comebacks
print("=== TOP 5 HISTORICAL COMEBACK DRIVES (2018–2025) ===")
display(valid_classified.sort_values('PositionDelta', ascending=False)[
    ['Season', 'Round', 'EventName', 'Abbreviation', 'CanonicalTeam', 'GridPosition', 'FinalPosition', 'PositionDelta']
].head(5))
""")
    )

    # 10. Target Variable Validation
    cells.append(
        new_markdown_cell("""## 10. Target Variable Validation

Our target variable is `FinalPosition` (1.0 to 20.0).
We verify:
1. Target boundaries are strictly between 1.0 and 20.0.
2. Exactly 2 non-starters have `IsTargetAvailable = False`.
3. Non-starters are preserved for data completeness but filtered out from supervised regression training sets.
""")
    )
    cells.append(
        new_code_cell("""target_report = validate_target_variable(df_cleaned)
print("=== TARGET VARIABLE VALIDATION REPORT ===")
for k, v in target_report.items():
    print(f"  {k}: {v}")

plt.figure(figsize=(10, 4))
sns.countplot(data=df_cleaned[df_cleaned['IsTargetAvailable'] == True], x='FinalPosition', color='crimson')
plt.title('Target Variable Distribution (FinalPosition: 1 to 20)', fontsize=12, weight='bold')
plt.xlabel('Official Finishing Position')
plt.ylabel('Count')
plt.show()
""")
    )

    # 11. Pre-Race Feature Selection and Leakage Prevention
    cells.append(
        new_markdown_cell("""## 11. Pre-Race Feature Selection and Leakage Prevention

**Strict Rule:** No information generated during or after the race may be used as a predictive feature.

| Feature Category | Features Included | Status |
| :--- | :--- | :--- |
| **Pre-Race Predictors** | `GridPosition`, `QualifyingPosition`, `StartedFromPitLane`, `Q_DeltaToPole`, `Q2_Reached`, `Q3_Reached`, `HasSprint`, `SprintPosition_Cleaned`, `SprintPoints_Cleaned`, `CanonicalTeam`, `DriverId`, `EventName` | **ALLOWED** |
| **Prediction Target** | `FinalPosition` | **TARGET ONLY** |
| **Post-Race Outcomes (Leakage)** | `Position`, `ClassifiedPosition`, `Status`, `Points`, `Time`, `Time_seconds`, `DNF` | **STRICTLY EXCLUDED** |
""")
    )
    cells.append(
        new_code_cell("""print("Numerical Pre-Race Predictors:")
print(NUMERICAL_PRE_RACE_FEATURES)

print("\\nCategorical Pre-Race Predictors:")
print(CATEGORICAL_PRE_RACE_FEATURES)

# Leakage check verification
is_clean, leaks = validate_no_leakage(NUMERICAL_PRE_RACE_FEATURES + CATEGORICAL_PRE_RACE_FEATURES)
print(f"\\nLeakage Verification: {'PASSED (Zero Leakage)' if is_clean else 'FAILED'}")
""")
    )

    # 12. Preprocessing Pipeline Construction
    cells.append(
        new_markdown_cell("""## 12. Preprocessing Pipeline Construction

We construct a Scikit-learn `ColumnTransformer` pipeline:
- **Numerical:** `SimpleImputer(strategy='median')` followed by `StandardScaler()`.
- **Categorical:** `SimpleImputer(strategy='constant', fill_value='missing')` followed by `OneHotEncoder(handle_unknown='ignore')`.

**Critical Requirement:** The pipeline is fit **only on the training split (2018–2023)**.
Validation (2024) and Test (2025) datasets are strictly transformed without fitting.
""")
    )
    cells.append(
        new_code_cell("""preprocessor = get_preprocessor_pipeline()
print("Constructed Preprocessing Pipeline:")
print(preprocessor)
""")
    )

    # 13. Chronological Data Partitioning
    cells.append(
        new_markdown_cell("""## 13. Chronological Data Partitioning

We partition the cleaned dataset chronologically:
- **Train:** 2018–2023 (6 seasons, 2,460 records)
- **Validation:** 2024 (1 season, 479 records)
- **Test:** 2025 (1 season, 479 records)
""")
    )
    cells.append(
        new_code_cell("""train_df, val_df, test_df = chronological_split(df_cleaned, target_available_only=False)

print("=== CHRONOLOGICAL PARTITIONS ===")
print(f"Training Set (2018–2023):   {train_df.shape[0]:,} rows ({train_df.shape[0]/len(df_cleaned)*100:.1f}%)")
print(f"Validation Set (2024):       {val_df.shape[0]:,} rows ({val_df.shape[0]/len(df_cleaned)*100:.1f}%)")
print(f"Test Set (2025, Untouched):  {test_df.shape[0]:,} rows ({test_df.shape[0]/len(df_cleaned)*100:.1f}%)")

split_res = validate_temporal_split(train_df, val_df, test_df)
print(f"\\nTemporal Split Strict Validation: {split_res['is_valid']}")
""")
    )

    cells.append(
        new_code_cell("""# Fit pipeline on TRAIN only
train_valid = train_df[train_df['IsTargetAvailable'] == True]
preprocessor.fit(train_valid)

# Transform each split
X_train_trans = preprocessor.transform(train_valid)
X_val_trans = preprocessor.transform(val_df)
X_test_trans = preprocessor.transform(test_df)

print("Transformed Feature Matrix Dimensions:")
print(f"  X_train: {X_train_trans.shape}")
print(f"  X_val:   {X_val_trans.shape}")
print(f"  X_test:  {X_test_trans.shape}")
print(f"  Any NaNs in Transformed Matrices? Train={np.isnan(X_train_trans).any()}, Val={np.isnan(X_val_trans).any()}, Test={np.isnan(X_test_trans).any()}")
""")
    )

    # 14. Dataset Validation Checks
    cells.append(
        new_markdown_cell("""## 14. Dataset Validation Checks

We execute the full test and validation suite on the cleaned analytical dataset.
""")
    )
    cells.append(
        new_code_cell("""val_suite_report = run_full_validation_suite(df_cleaned)
print("=== FULL DATASET VALIDATION SUITE RESULTS ===")
for check, status in val_suite_report.items():
    print(f"  {check}: {status}")
assert val_suite_report['overall_valid'] is True, "Validation failed!"
""")
    )

    # 15. Dataset Export
    cells.append(
        new_markdown_cell("""## 15. Dataset Export

We persist all cleaned and partitioned datasets along with the formal data dictionary:
- `data/interim/cleaned_f1_data.csv`
- `data/processed/train.csv`
- `data/processed/val.csv`
- `data/processed/test.csv`
- `data/processed/data_dictionary.csv`
""")
    )
    cells.append(
        new_code_cell("""interim_dir = PROJECT_ROOT / 'data' / 'interim'
processed_dir = PROJECT_ROOT / 'data' / 'processed'
interim_dir.mkdir(parents=True, exist_ok=True)
processed_dir.mkdir(parents=True, exist_ok=True)

df_cleaned.to_csv(interim_dir / 'cleaned_f1_data.csv', index=False)
train_df.to_csv(processed_dir / 'train.csv', index=False)
val_df.to_csv(processed_dir / 'val.csv', index=False)
test_df.to_csv(processed_dir / 'test.csv', index=False)

data_dict = create_data_dictionary()
data_dict.to_csv(processed_dir / 'data_dictionary.csv', index=False)

print("Export completed successfully:")
print(f"  - {interim_dir / 'cleaned_f1_data.csv'}")
print(f"  - {processed_dir / 'train.csv'}")
print(f"  - {processed_dir / 'val.csv'}")
print(f"  - {processed_dir / 'test.csv'}")
print(f"  - {processed_dir / 'data_dictionary.csv'} ({len(data_dict)} columns documented)")
""")
    )

    cells.append(
        new_code_cell("""# Display sample of Data Dictionary
print("Data Dictionary Sample:")
display(data_dict.head(10))
""")
    )

    # 16. Summary and Transition to Phase 4
    cells.append(
        new_markdown_cell("""## 16. Summary and Transition to Phase 4

### Phase 3 Accomplishments:
1. **Audited & Sanitized:** All 3,418 records (2018–2025) verified with zero unexpected duplicates.
2. **Missing Values Resolved:** Distinct handling of structural sprint absences, qualifying session progressions, and non-starters.
3. **Categorical Lineages:** Standardized 19 historical entrant names into 10 canonical team lineages while preserving original labels.
4. **Target Variable Sanitized:** `FinalPosition` bounded (1.0–20.0), with non-starters isolated.
5. **Zero Data Leakage:** Pre-race features strictly segregated from post-race outcome metrics.
6. **Chronological Evaluation Strategy:** Train (2018–2023), Validation (2024), and Test (2025) splits exported and ready.

---

### Transition to Phase 4: Exploratory Data Analysis (EDA)
In Phase 4, we will:
- Explore correlations between grid position, qualifying pace delta, and final race position.
- Analyze circuit-specific characteristics (overtaking difficulty, DNF probability).
- Evaluate team dominance cycles and driver performance trajectories across seasons.
""")
    )

    nb.cells = cells

    nb_path = PROJECT_ROOT / "notebooks" / "03_Data_Cleaning_Preprocessing.ipynb"
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook created at: {nb_path} with {len(nb.cells)} cells.")
    return nb_path


if __name__ == "__main__":
    build_notebook()
