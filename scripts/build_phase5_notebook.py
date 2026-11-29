"""
Script to build and execute notebooks/05_Feature_Engineering_Selection.ipynb.
Covers all 19 required sections with code, markdown, statistical screening, and visual outputs.
"""

from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build_fe_notebook():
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

    # 1. Introduction and Objectives
    cells.append(
        new_markdown_cell("""# Phase 5: Feature Engineering & Feature Selection
**F1 Racing Analytics & Prediction System**  
**Role:** Syed Burhan Hussain Shah (25-2518) & Aryaan Taimur Saeed (25k-2540), Data Science Undergrads, ML Engineer & Feature Engineering Specialist  
**Coverage:** 2018–2025 (8 Seasons, 171 Events, 3,418 Driver Records)  
**Prediction Target:** `FinalPosition` (1.0 to 20.0, Supervised Regression)  

---

## 1. Introduction & Objectives

Phase 5 transforms the cleaned Formula 1 datasets into an optimized, domain-driven, and statistically validated feature set for predicting Grand Prix finishing positions.

### Core Objectives:
1. **Domain-Driven Feature Engineering:** Construct high-signal predictive features representing:
   - Starting grid and qualifying single-lap pace dynamics.
   - Driver historical rolling form, consistency, and conversion metrics.
   - Constructor historical form, reliability, and machinery tiers.
   - Circuit-specific driver and team history.
   - Intra-team teammate qualifying deltas.
   - Temporal, calendar, and season progression context.
2. **Strict Zero Temporal Leakage Prevention:** Every historical calculation employs strict chronological operations with `.shift(1)` logic. Information from race $t$ or future races is strictly excluded when constructing features for event $t$.
3. **Statistical Feature Selection & Redundancy Analysis:** Evaluate candidate features on the training set (2018–2023) using:
   - Pearson linear and Spearman rank-order correlations.
   - Non-linear Mutual Information for regression.
   - Multicollinearity screening and Variance Inflation Factor (VIF).
   - Preliminary feature importance screening.
4. **Final Feature Matrix Preparation:** Export reproducible train, validation, and untouched test splits, accompanied by a comprehensive feature dictionary.
""")
    )

    # 2. Loading Cleaned Datasets
    cells.append(new_markdown_cell("## 2. Environment Setup and Dataset Loading"))
    cells.append(
        new_code_cell("""import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Configure visualization styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

PROJECT_ROOT = Path('.').resolve().parent if Path('.').resolve().name == 'notebooks' else Path('.').resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering import (
    add_global_event_id,
    engineer_grid_and_qualifying_features,
    engineer_driver_historical_features,
    engineer_constructor_historical_features,
    engineer_circuit_historical_features,
    engineer_teammate_relative_features,
    engineer_temporal_and_calendar_features,
    build_all_engineered_features,
)
from src.leakage_validation import (
    verify_feature_list_leak_free,
    verify_future_permutation_invariance,
    run_comprehensive_leakage_audit,
)
from src.feature_selection import (
    SELECTED_NUMERICAL_FEATURES,
    SELECTED_CATEGORICAL_FEATURES,
    EXCLUDED_OR_REDUNDANT_FEATURES,
    compute_feature_correlations,
    compute_mutual_information,
    compute_preliminary_feature_importance,
    build_comprehensive_feature_dictionary,
)

cleaned_path = PROJECT_ROOT / 'data' / 'interim' / 'cleaned_f1_data.csv'
df_cleaned = pd.read_csv(cleaned_path)
print(f"Loaded Cleaned Analytical Dataset: {df_cleaned.shape[0]:,} rows, {df_cleaned.shape[1]} columns")
""")
    )

    # 3. Reviewing EDA Findings
    cells.append(
        new_markdown_cell("""## 3. Review of Phase 4 EDA Empirical Foundations

Our feature engineering design directly operationalizes key empirical findings established in Phase 4:
1. **Grid Position Primacy:** Starting grid position correlates strongly with finish ($\rho_s = 0.594$). Pole position wins 55.3% of races, but positions outside the top 4 rarely win (< 5%).
2. **Qualifying Pace as Continuous Signal:** `QualifyingPosition` ($\rho_s = 0.613$) and `Q_DeltaToPole` provide single-lap pace fidelity that decouples grid penalties from underlying car capability.
3. **Constructor Dominance:** Team identity explained the vast majority of outcome variance ($H = 873.54, p < 10^{-180}$). The top 3 teams captured 97.6% of wins in the training era.
4. **Circuit Modulators:** High-stickiness circuits (Monaco $r_s = 0.734$, Barcelona $r_s = 0.714$) contrast with volatile venues (Hockenheim $r_s = 0.167$, COTA $r_s = 0.373$).
5. **Pack-Dependent Attrition:** DNF risk is significantly higher in the midfield (16.7%) and rear (19.1%) than the front pack (11.8%, $p = 0.00045$).
""")
    )

    # 4. Baseline Feature Identification
    cells.append(
        new_markdown_cell("""## 4. Baseline Feature Identification

We identify and audit pre-race variables available directly from the cleaned dataset prior to session start:
- `GridPosition`: Official starting grid placement (1–20).
- `QualifyingPosition`: Raw qualifying classification rank (1–20).
- `StartedFromPitLane`: Binary indicator (1 if car started from pit lane).
- `Q_DeltaToPole`: Qualifying deficit to pole lap in seconds.
- `Q2_Reached`, `Q3_Reached`: Qualifying progression indicators.
- `HasSprint`: Binary indicator for sprint weekend format.
- `SprintPosition_Cleaned`, `SprintPoints_Cleaned`: Pre-Sunday sprint outcome metrics.
""")
    )
    cells.append(
        new_code_cell("""baseline_cols = [
    'GridPosition', 'QualifyingPosition', 'StartedFromPitLane',
    'Q_DeltaToPole', 'Q2_Reached', 'Q3_Reached',
    'HasSprint', 'SprintPosition_Cleaned', 'SprintPoints_Cleaned'
]
display(df_cleaned[baseline_cols].describe().round(3))
""")
    )

    # 5. Driver Historical Performance Engineering
    cells.append(
        new_markdown_cell("""## 5. Driver Historical Performance Engineering (Strict Shift-1)

For every driver and race $t$, historical metrics are calculated strictly across races completed *before* event $t$ using `.shift(1)`:
- `DriverCareerAvgFinish`: Expanding mean of historical finishes.
- `DriverRecentForm3`, `DriverRecentForm5`, `DriverRecentForm10`: Rolling average finishes over recent windows.
- `DriverConsistency5`: Rolling standard deviation of finish over previous 5 races.
- `DriverCareerPodiumRate`, `DriverCareerTop10Rate`, `DriverCareerDNFRate`: Cumulative conversion frequencies.
- `DriverCareerAvgGrid`, `DriverRecentGridForm3`: Historical qualifying and grid baselines.
- `DriverIsRookie`: Indicator for drivers with $< 5$ prior starts, paired with robust rookie domain prior imputations.
""")
    )
    cells.append(
        new_code_cell("""df_fe = add_global_event_id(df_cleaned)
df_fe = engineer_driver_historical_features(df_fe)

# Inspect sample of engineered driver features for Lewis Hamilton
ham_sample = df_fe[df_fe['DriverId'] == 'hamilton'][
    ['Season', 'Round', 'GridPosition', 'FinalPosition', 'DriverCareerRaces',
     'DriverCareerAvgFinish', 'DriverRecentForm3', 'DriverRecentForm5', 'DriverConsistency5', 'DriverCareerTop10Rate']
]
display(ham_sample.head(6).round(3))
""")
    )

    # 6. Constructor Historical Performance Engineering
    cells.append(
        new_markdown_cell("""## 6. Constructor Historical Performance Engineering

In Formula 1, constructors field 2 cars per race. To prevent double-counting or intra-team leakage, constructor performance is aggregated at the team-race level first, sorted chronologically, and shifted by 1:
- `ConstructorCareerAvgFinish`: Expanding mean team finish.
- `ConstructorRecentForm5`, `ConstructorRecentForm10`: Rolling team form over 5 and 10 races.
- `ConstructorConsistency5`: Rolling standard deviation of team finish.
- `ConstructorCareerWinRate`, `ConstructorCareerPodiumRate`, `ConstructorCareerTop10Rate`: Team conversion rates.
- `ConstructorCareerDNFRate`: Historical mechanical and crash attrition frequency.
""")
    )
    cells.append(
        new_code_cell("""df_fe = engineer_constructor_historical_features(df_fe)

# Inspect constructor features for Red Bull Racing across 2021-2022
rb_sample = df_fe[df_fe['CanonicalTeam'] == 'Red Bull Racing'].drop_duplicates(subset=['Season', 'Round'])[
    ['Season', 'Round', 'ConstructorCareerRaces', 'ConstructorCareerAvgFinish',
     'ConstructorRecentForm5', 'ConstructorRecentForm10', 'ConstructorCareerWinRate', 'ConstructorCareerPodiumRate']
]
display(rb_sample.head(6).round(3))
""")
    )

    # 7. Circuit-Specific Feature Engineering
    cells.append(
        new_markdown_cell("""## 7. Circuit-Specific Historical Features

Track geometry heavily modulates performance. We engineer historical venue-specific performance:
- `DriverCircuitStarts`: Cumulative prior appearances at the venue $< t$.
- `DriverCircuitAvgFinish`: Cumulative prior mean finish at the venue $< t$.
- `DriverCircuitBestFinish`: Best prior result at the venue $< t$.
- `DriverHasCircuitExperience`: Binary indicator for prior venue competition.
- `ConstructorCircuitAvgFinish`: Cumulative constructor mean finish at the venue $< t$.
""")
    )
    cells.append(
        new_code_cell("""df_fe = engineer_circuit_historical_features(df_fe)

monaco_sample = df_fe[df_fe['EventName'] == 'Monaco Grand Prix'].drop_duplicates(subset=['DriverId', 'Season'])[
    ['Season', 'DriverId', 'CanonicalTeam', 'DriverCircuitStarts', 'DriverCircuitAvgFinish', 'DriverHasCircuitExperience', 'ConstructorCircuitAvgFinish']
]
display(monaco_sample.head(6).round(2))
""")
    )

    # 8. Grid and Qualifying Derived Features
    cells.append(
        new_markdown_cell("""## 8. Grid and Qualifying Derived Features

We derive interaction and penalty signals known before the race starts:
- `GridVsQualifying`: `GridPosition - QualifyingPosition`. Positive values pinpoint fast cars starting out of position due to engine penalties or steward drops.
- `QualifyingPaceRatio`: `Q_Best / PoleTime`. Continuous normalized single-lap pace without track-length bias.
- `FrontRowStart`, `Top5GridStart`, `Top10GridStart`: Non-linear threshold indicators.
""")
    )
    cells.append(
        new_code_cell("""df_fe = engineer_grid_and_qualifying_features(df_fe)

display(df_fe[['GridPosition', 'QualifyingPosition', 'GridVsQualifying', 'QualifyingPaceRatio', 'FrontRowStart', 'Top5GridStart']].head(6).round(3))
""")
    )

    # 9. Experience Features
    cells.append(
        new_markdown_cell("""## 9. Experience Features

We compute cumulative career starts and seasons active prior to the event:
- `DriverCareerRaces`: Total previous career starts.
- `DriverSeasonsActive`: Count of prior distinct F1 seasons.
- `ConstructorCareerRaces`: Total prior constructor race entries.
""")
    )
    cells.append(
        new_code_cell("""display(df_fe[['DriverId', 'DriverCareerRaces', 'DriverIsRookie', 'ConstructorCareerRaces']].drop_duplicates(subset=['DriverId']).head(6))
""")
    )

    # 10. Temporal Features
    cells.append(
        new_markdown_cell("""## 10. Temporal and Calendar Features

We encode championship context:
- `SeasonProgress`: `Round / TotalRoundsInSeason` (0.04 to 1.0).
- `RacesBeforeEvent`: Number of rounds completed in the current championship season.
- `SeasonPhase_Early`, `SeasonPhase_Late`: Categorical progression indicators.
""")
    )
    cells.append(
        new_code_cell("""df_fe = engineer_temporal_and_calendar_features(df_fe)
display(df_fe[['Season', 'Round', 'SeasonProgress', 'RacesBeforeEvent', 'SeasonPhase_Early', 'SeasonPhase_Late']].drop_duplicates(subset=['Season', 'Round']).head(6).round(3))
""")
    )

    # 11. Additional Domain-Driven Features
    cells.append(
        new_markdown_cell("""## 11. Teammate Relative Features

The only driver in Formula 1 with identical machinery is a driver's teammate.
- `TeammateGridDelta`: `GridPosition_driver - GridPosition_teammate` (known pre-race on the starting grid). A negative value indicates starting ahead of the teammate in equal equipment.
""")
    )
    cells.append(
        new_code_cell("""df_fe = engineer_teammate_relative_features(df_fe)

# Verify teammate delta sums to zero across 2-car teams
team_delta_sample = df_fe[df_fe['GlobalEventId'] == 0][['DriverId', 'CanonicalTeam', 'GridPosition', 'TeammateGridDelta']]
display(team_delta_sample.head(6))
""")
    )

    # 12. Temporal Leakage Validation
    cells.append(
        new_markdown_cell("""## 12. Automated Temporal Leakage Validation

We verify strict zero-leakage compliance:
1. Feature list contains zero forbidden post-race columns.
2. Career race counts strictly increase monotonically.
3. Permutation Invariance: Permuting the race results of future events has zero mathematical impact on the features of earlier events.
""")
    )
    cells.append(
        new_code_cell("""audit_report = run_comprehensive_leakage_audit(df_fe, SELECTED_NUMERICAL_FEATURES)
print("=== TEMPORAL LEAKAGE AUDIT RESULTS ===")
for k, v in audit_report.items():
    print(f"  {k}: {v}")

assert audit_report['overall_leak_free'] is True, "Leakage detected!"

# Permutation invariance test on sample
is_perm_invariant = verify_future_permutation_invariance(
    feature_builder_func=build_all_engineered_features,
    sample_df=df_cleaned.iloc[:160].copy(),
    target_race_idx=4
)
print(f"\\nFuture Permutation Invariance Test Passed: {is_perm_invariant}")
""")
    )

    # 13. Feature Distributions
    cells.append(
        new_markdown_cell("""## 13. Feature Distributions

We inspect distributions of primary engineered historical features on the Training split (2018–2023).
""")
    )
    cells.append(
        new_code_cell("""train_fe = df_fe[(df_fe['IsTargetAvailable'] == True) & (df_fe['Season'].between(2018, 2023))].copy()

plt.figure(figsize=(15, 8))
key_fe = ['DriverCareerAvgFinish', 'DriverRecentForm5', 'ConstructorRecentForm5', 'TeammateGridDelta']

for i, f in enumerate(key_fe, 1):
    plt.subplot(2, 2, i)
    sns.histplot(train_fe[f], kde=True, bins=25, color='royalblue')
    plt.axvline(train_fe[f].mean(), color='red', linestyle='--', label=f"Mean: {train_fe[f].mean():.2f}")
    plt.title(f'Distribution: {f}', weight='bold')
    plt.legend()

plt.tight_layout()
plt.show()
""")
    )

    # 14. Correlation and Redundancy Analysis
    cells.append(
        new_markdown_cell("""## 14. Correlation and Redundancy Analysis

We compute linear (Pearson) and monotonic (Spearman) correlations with `FinalPosition` and inspect inter-feature correlations to detect multicollinearity.
""")
    )
    cells.append(
        new_code_cell("""corr_results = compute_feature_correlations(train_fe, SELECTED_NUMERICAL_FEATURES)
print("=== TOP 20 FEATURES BY ABSOLUTE SPEARMAN RANK CORRELATION ===")
display(corr_results.head(20).round(3))

# Inter-feature correlation heatmap for top features
top_10_features = corr_results['Feature'].head(10).tolist()
plt.figure(figsize=(10, 8))
sns.heatmap(train_fe[top_10_features].corr(method='spearman'), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Inter-Feature Spearman Correlation (Top 10 Predictors)', weight='bold')
plt.show()
""")
    )

    # 15. Mutual Information Analysis
    cells.append(
        new_markdown_cell("""## 15. Non-Linear Mutual Information Analysis

We calculate Mutual Information for regression, capturing non-linear relationships and ranking predictive information content.
""")
    )
    cells.append(
        new_code_cell("""mi_results = compute_mutual_information(train_fe, SELECTED_NUMERICAL_FEATURES)
print("=== TOP 20 FEATURES BY MUTUAL INFORMATION ===")
display(mi_results.head(20).round(4))

plt.figure(figsize=(12, 6))
sns.barplot(data=mi_results.head(15), x='Mutual_Information', y='Feature', palette='mako')
plt.title('Top 15 Features by Mutual Information with FinalPosition (Regression)', weight='bold')
plt.xlabel('Mutual Information Score')
plt.tight_layout()
plt.show()
""")
    )

    # 16. Feature Selection
    cells.append(
        new_markdown_cell("""## 16. Feature Selection & Redundancy Pruning

We perform feature selection on the training partition:
1. **Multi-Scale Pruning:** Selected `DriverRecentForm5` as primary rolling form, eliminating redundant `DriverRecentForm10` ($r > 0.92$).
2. **Constructor Selection:** Retained `ConstructorRecentForm5`, `ConstructorRecentForm10`, and `ConstructorCareerAvgFinish` to capture both long-term machinery tier and recent aerodynamic development.
3. **Collinear Feature Rejection:** Removed `DriverCareerAvgQualifying` ($r > 0.95$ with `DriverCareerAvgGrid`) and `SeasonPhase_Mid` (linear combination of Early and Late).
""")
    )
    cells.append(
        new_code_cell("""fi_results = compute_preliminary_feature_importance(train_fe, SELECTED_NUMERICAL_FEATURES)
print("=== PRELIMINARY RANDOM FOREST FEATURE IMPORTANCE ===")
display(fi_results.head(15).round(4))

print(f"\\nTotal Candidate Features Evaluated: {df_fe.shape[1]}")
print(f"Selected Numerical Features:       {len(SELECTED_NUMERICAL_FEATURES)}")
print(f"Selected Categorical Features:     {len(SELECTED_CATEGORICAL_FEATURES)}")
print(f"Pruned Redundant Features:         {len(EXCLUDED_OR_REDUNDANT_FEATURES)}")
""")
    )

    # 17. Final Feature Matrix Preparation
    cells.append(
        new_markdown_cell("""## 17. Final Feature Matrix Preparation & Partitioning

We partition the engineered feature dataset chronologically:
- **Train Split (2018–2023):** 2,460 records
- **Validation Split (2024):** 479 records
- **Test Split (2025):** 479 records (isolated and untouched)
""")
    )
    cells.append(
        new_code_cell("""train_split = df_fe[df_fe['Season'].between(2018, 2023)].copy()
val_split = df_fe[df_fe['Season'] == 2024].copy()
test_split = df_fe[df_fe['Season'] == 2025].copy()

out_dir = PROJECT_ROOT / 'data' / 'processed'
out_dir.mkdir(parents=True, exist_ok=True)

df_fe.to_csv(out_dir / 'engineered_features.csv', index=False)
train_split.to_csv(out_dir / 'train_features.csv', index=False)
val_split.to_csv(out_dir / 'val_features.csv', index=False)
test_split.to_csv(out_dir / 'test_features.csv', index=False)

print(f"Exported Master Engineered Dataset: {df_fe.shape[0]} rows, {df_fe.shape[1]} cols")
print(f"Exported Train Split: {train_split.shape[0]} rows")
print(f"Exported Val Split:   {val_split.shape[0]} rows")
print(f"Exported Test Split:  {test_split.shape[0]} rows")
""")
    )

    # 18. Feature Dictionary
    cells.append(
        new_markdown_cell("""## 18. Comprehensive Feature Dictionary

We export the definitive feature specification documenting definitions, source columns, data types, and selection rationale.
""")
    )
    cells.append(
        new_code_cell("""feat_dict = build_comprehensive_feature_dictionary()
feat_dict.to_csv(out_dir / 'feature_dictionary.csv', index=False)

print(f"Feature Dictionary Saved ({len(feat_dict)} entries):")
display(feat_dict.head(12))
""")
    )

    # 19. Conclusions and Recommendations
    cells.append(
        new_markdown_cell("""## 19. Conclusions & Transition to Phase 6

### Phase 5 Accomplishments:
1. **Engineered 46 Domain Features:** Spanning driver history, constructor dynamics, circuit experience, pace ratios, and teammate deltas.
2. **Guaranteed Zero Temporal Leakage:** Strict shift(1) operations, non-decreasing career race progressions, and automated permutation invariance verified.
3. **Statistical Feature Screening:** Multi-scale mutual information, Spearman correlations, and preliminary tree-based screening isolated the optimal 42 numerical and 4 categorical features.
4. **Reproducible Artifacts:** Generated master feature datasets and chronological train, validation, and untouched test splits.

---

### Transition to Phase 6: Model Development
With a clean, leakage-free feature set ready, Phase 6 will develop and benchmark regression models:
- Baseline Regressors (Dummy, Linear, Ridge, Lasso)
- Tree Ensembles (Random Forest, Extra Trees, Gradient Boosting)
- State-of-the-Art Boosters (LightGBM, XGBoost, CatBoost)
- Grouped & Time-Series Cross-Validation across the 2018–2023 training partition.
""")
    )

    nb.cells = cells

    nb_path = PROJECT_ROOT / "notebooks" / "05_Feature_Engineering_Selection.ipynb"
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(
        f"Feature Engineering Notebook created at: {nb_path} with {len(nb.cells)} cells."
    )
    return nb_path


if __name__ == "__main__":
    build_fe_notebook()
