# Phase 5: Feature Engineering & Feature Selection Report
**Project:** F1 Racing Analytics & Prediction System  
**Role:** Syed Burhan Hussain Shah (25-2518) & Aryaan Taimur Saeed (25k-2540), Data Science Undergrads  
**Date:** November 2026  
**Scope:** 2018–2025 Seasons (171 Grand Prix Events, 3,418 Driver Entries)  
**Prediction Target:** `FinalPosition` (1.0 to 20.0, Supervised Regression)  
**Status:** Completed & Validated  

---

## 1. Executive Summary

This report establishes the engineering certification and statistical justification for **Phase 5 (Feature Engineering & Feature Selection)**. Building upon the empirical discoveries from Phase 4 EDA, we transformed the cleaned dataset into a predictive feature repository.

### Key Milestones Achieved:
1. **Guaranteed Zero Temporal Leakage:** Every historical driver, constructor, and circuit performance feature is computed using strict chronological operations with `.shift(1)` logic. No race result from event $t$ or future events ($> t$) influences the features for event $t$.
2. **Comprehensive Feature Expansion:** Expanded the feature set from 47 base cleaned columns to **93 total columns**, constructing **46 domain-engineered predictive features**.
3. **Statistical Screening & Selection:** Using Pearson/Spearman correlations, non-linear Mutual Information for regression, and preliminary tree-based importance screening, we isolated **42 optimal numerical features** and **4 core categorical features**, formally pruning **15 redundant or noisy variables**.
4. **Automated Leakage Audit Passed:** Verified 100% compliance across automated permutation invariance tests, non-decreasing career race monotonicity, and forbidden column elimination.
5. **Deterministic Chronological Partitions:**
   - **Training Set (2018–2023):** 2,460 rows (2,455 valid targets for supervised loss).
   - **Validation Set (2024):** 479 rows.
   - **Test Set (2025):** 479 rows (strictly untouched for model development).

---

## 2. Feature Count Summary

| Metric | Count | Description |
| :--- | :---: | :--- |
| **Original Cleaned Columns** | 47 | Base attributes from Phase 3 cleaning and FastF1 sessions |
| **Total Features in Master Engineered Dataset** | **93** | Full dataset with all base, context, and engineered columns |
| **Total Domain-Engineered Features Created** | **46** | New mathematical features constructed in Phase 5 |
| **Selected Numerical Features for Modeling** | **42** | Retained high-signal predictors for Phase 6 regression |
| **Selected Categorical Features for Modeling** | **4** | `CanonicalTeam`, `TeamId`, `DriverId`, `EventName` |
| **Formally Pruned / Excluded Features** | **15** | Highly collinear, noisy, or redundant variables |
| **Prediction Target** | **1** | `FinalPosition` (1.0 to 20.0) |

---

## 3. Detailed Feature Engineering Methodology

### 3.1 Grid & Qualifying Derived Features
In modern Formula 1, starting grid position is the strongest single predictor of race finish, but penalties and pace discrepancies introduce critical predictive adjustments.
- `GridVsQualifying` ($\text{GridPosition} - \text{QualifyingPosition}$): Positive values pinpoint fast cars starting out of position due to power unit or gearbox penalties (e.g. +5 means starting 5 slots behind qualifying rank).
- `QualifyingPaceRatio` ($\frac{Q\_Best}{\text{PoleTime}}$): Ratio of a driver's best qualifying lap to the session pole lap. Normalizes car pace across varying track lengths (e.g. 1.015 indicates 1.5% deficit).
- `FrontRowStart` ($\text{Grid} \le 2$), `Top5GridStart` ($\text{Grid} \le 5$), `Top10GridStart` ($\text{Grid} \le 10$): Non-linear binary indicators capturing the steep decay curve in podium and points probabilities discovered in Phase 4.

### 3.2 Driver Historical Performance Features (Shift-1)
For each driver, all historical calculations sort chronologically across global events and apply `.shift(1)` before computing rolling or expanding statistics:
- **Expanding Career Baselines:** `DriverCareerAvgFinish`, `DriverCareerAvgGrid`, `DriverCareerPodiumRate`, `DriverCareerTop10Rate`, `DriverCareerDNFRate`.
- **Multi-Scale Rolling Form:** `DriverRecentForm3` (short-term momentum), `DriverRecentForm5` (medium-term form), `DriverRecentForm10` (longer-term baseline).
- **Driver Consistency:** `DriverConsistency5` (rolling standard deviation of finishes over the last 5 races).
- **Rookie / Low-Sample Imputation:** Drivers with $< 5$ prior career starts are flagged via `DriverIsRookie = 1` and imputed with domain priors (career average finish = 14.0, consistency = 4.5, top 10 rate = 0.15), preventing high-variance cold-start distortion.

### 3.3 Constructor Historical Performance Features (Shift-1)
Constructors field two cars per race. To avoid double-counting or intra-team leakage, constructor metrics are aggregated at the **team-race level first**, sorted chronologically, and shifted by 1:
- `ConstructorCareerAvgFinish`, `ConstructorCareerAvgGrid`: Long-term machinery baseline tier.
- `ConstructorRecentForm5`, `ConstructorRecentForm10`: Medium-term rolling team form capturing in-season aerodynamic development and upgrades.
- `ConstructorConsistency5`: Team finishing variance over recent races.
- `ConstructorCareerWinRate`, `ConstructorCareerPodiumRate`, `ConstructorCareerTop10Rate`: Team conversion rates.
- `ConstructorCareerDNFRate`: Historical mechanical and crash attrition frequency.

### 3.4 Circuit-Specific Historical Features
Different track layouts create distinct demands on single-lap pace vs. racecraft:
- `DriverCircuitAvgFinish`, `DriverCircuitBestFinish`, `DriverCircuitStarts`: Driver's cumulative performance at the specific venue prior to round $t$.
- `ConstructorCircuitAvgFinish`: Team's cumulative average finish at the venue prior to round $t$.
- `DriverHasCircuitExperience`, `ConstructorHasCircuitExperience`: Binary flags indicating whether prior appearances exist at the venue. Fallback imputation maps to general career averages when venue experience is absent.

### 3.5 Teammate Relative Features
The teammate is the sole competitor operating identical machinery:
- `TeammateGridDelta` ($\text{GridPosition}_{\text{driver}} - \text{GridPosition}_{\text{teammate}}$): Measured on the starting grid. A negative delta indicates starting ahead of the teammate in equal equipment (e.g. -2.0 means 2 places ahead of teammate).

### 3.6 Temporal and Calendar Progression Features
- `SeasonProgress` ($\frac{\text{Round}}{\text{TotalRoundsInSeason}}$): Continuous indicator of championship progression (0.04 to 1.0).
- `RacesBeforeEvent` ($\text{Round} - 1$): Number of rounds completed in the current season.
- `SeasonPhase_Early` ($\text{Round} \le 6$), `SeasonPhase_Late` ($\text{Round} > 16$): Phase indicators capturing early-season volatility vs. late-season championship settling.
- `DriverSeasonsActive`: Count of prior championship seasons active.

---

## 4. Feature Selection Methodology & Statistical Screenings

All feature selection was executed strictly on the **Training partition (2018–2023, $N = 2,455$ valid targets)**.

### 4.1 Top Features by Mutual Information (Non-Linear Signal)

| Rank | Feature Name | Category | Mutual Information Score | Spearman Correlation ($\rho_s$) |
| :---: | :--- | :--- | :---: | :---: |
| 1 | `QualifyingPosition` | Pre-Race Grid | **0.3883** | **+0.6126** |
| 2 | `GridPosition` | Pre-Race Grid | **0.3634** | **+0.5939** |
| 3 | `DriverRecentForm10` | Driver History | **0.3310** | **+0.5651** |
| 4 | `Q_DeltaToPole` | Pace Metric | **0.3175** | **+0.5577** |
| 5 | `QualifyingPaceRatio` | Pace Metric | **0.3010** | **+0.5694** |
| 6 | `ConstructorRecentForm10` | Constructor History | **0.3000** | **+0.5838** |
| 7 | `ConstructorCareerAvgGrid` | Constructor History | **0.2812** | **+0.5403** |
| 8 | `DriverRecentGridForm3` | Driver History | **0.2807** | **+0.5364** |
| 9 | `DriverRecentForm5` | Driver History | **0.2755** | **+0.5401** |
| 10 | `ConstructorCareerPodiumRate`| Constructor History | **0.2583** | **-0.5361** |
| 11 | `DriverCareerAvgFinish` | Driver History | **0.2571** | **+0.5079** |
| 12 | `DriverCareerPodiumRate` | Driver History | **0.2559** | **-0.5088** |
| 13 | `ConstructorRecentForm5` | Constructor History | **0.2530** | **+0.5652** |
| 14 | `ConstructorCareerAvgFinish` | Constructor History | **0.2520** | **+0.5692** |
| 15 | `ConstructorCareerTop10Rate`| Constructor History | **0.2472** | **-0.5434** |

### 4.2 Multicollinearity & Redundancy Pruning Rationale

To prevent variance inflation in linear models and reduce tree dilution in gradient boosters, 15 features were formally excluded:

| Excluded Feature | Reason for Pruning & Empirical Justification |
| :--- | :--- |
| `DriverRecentForm10` | Redundant with `DriverRecentForm5` and `DriverCareerAvgFinish` ($r > 0.92$); Form5 provides responsive medium-term signal. |
| `DriverRecentGridForm3` | Redundant with current `GridPosition` and `DriverCareerAvgGrid` ($r > 0.94$). |
| `DriverCareerAvgQualifying` | High collinearity with `DriverCareerAvgGrid` ($r > 0.95$). |
| `DriverCareerWinRate` | Highly zero-inflated (only 6 drivers won in training); `DriverCareerPodiumRate` provides smoother continuous coverage. |
| `ConstructorRecentForm3` | Excessively volatile on a 3-race window; `ConstructorRecentForm5` provides optimal balance of stability and adaptability. |
| `ConstructorCircuitStarts` | Redundant with `ConstructorHasCircuitExperience` and general race experience. |
| `ConstructorCircuitBestFinish`| High collinearity with `ConstructorCircuitAvgFinish` ($r > 0.88$). |
| `DriverCircuitBestFinish` | High collinearity with `DriverCircuitAvgFinish` ($r > 0.89$). |
| `DriverCircuitStarts` | Redundant with `DriverHasCircuitExperience` and `DriverCareerRaces`. |
| `SeasonPhase_Mid` | Exactly collinear with `SeasonPhase_Early + SeasonPhase_Late` (perfect linear dependency). |
| `TeammateHeadToHeadPrior` | Severe zero-variance in rounds 1–4 of each season; `TeammateGridDelta` provides robust signal across all rounds. |
| `OriginalGridPosition` | Redundant with `GridPosition` and `StartedFromPitLane`. |
| `QualifyingPosition_Imputed` | Extremely sparse indicator (only 4 records); penalty dynamics captured cleanly by `GridVsQualifying`. |
| `Q_DeltaToPole_Imputed` | Captured continuously within `QualifyingPaceRatio` and `Q_DeltaToPole`. |
| `SprintGridPosition_Cleaned` | Collinear with Sunday `GridPosition` and `SprintPosition_Cleaned`. |

---

## 5. Temporal Leakage Audit Results

Rigorous automated validation was performed on the full engineered feature dataset:

| Audit Check | Test Description | Expected Result | Actual Result | Status |
| :---: | :--- | :--- | :---: | :---: |
| **Forbidden Column Scan** | Scan feature names for post-race outputs (`FinalPosition`, `Points`, `Time`, `Status`, `DNF`, etc.) | 0 forbidden columns | **0 found** | **PASSED** |
| **Monotonic Career Races** | Verify `DriverCareerRaces` strictly increases over global events | $\Delta \ge 0$ for all drivers | **100% Monotonic** | **PASSED** |
| **Monotonic Constructor Races**| Verify `ConstructorCareerRaces` strictly increases over global events | $\Delta \ge 0$ for all teams | **100% Monotonic** | **PASSED** |
| **Future Permutation Invariance**| Permute outcomes of future events ($> t$) and verify exact floating equality of features for event $t$ | $\text{atol} < 10^{-6}$ | **Identical ($\Delta = 0.0$)** | **PASSED** |
| **Debut Race Absence** | Verify un-imputed prior career statistics for driver race 1 are empty | Prior count = 0 | **Confirmed** | **PASSED** |

---

## 6. Final Selected Feature Set (For Phase 6 Modeling)

### Numerical Features (42 Features)
1. `GridPosition`
2. `QualifyingPosition`
3. `GridVsQualifying`
4. `QualifyingPaceRatio`
5. `Q_DeltaToPole`
6. `StartedFromPitLane`
7. `FrontRowStart`
8. `Top5GridStart`
9. `Top10GridStart`
10. `Q2_Reached`
11. `Q3_Reached`
12. `DriverCareerAvgFinish`
13. `DriverRecentForm3`
14. `DriverRecentForm5`
15. `DriverConsistency5`
16. `DriverCareerPodiumRate`
17. `DriverCareerTop10Rate`
18. `DriverCareerDNFRate`
19. `DriverCareerAvgGrid`
20. `DriverCareerRaces`
21. `DriverIsRookie`
22. `ConstructorCareerAvgFinish`
23. `ConstructorRecentForm5`
24. `ConstructorRecentForm10`
25. `ConstructorConsistency5`
26. `ConstructorCareerWinRate`
27. `ConstructorCareerPodiumRate`
28. `ConstructorCareerTop10Rate`
29. `ConstructorCareerDNFRate`
30. `ConstructorCareerAvgGrid`
31. `DriverCircuitAvgFinish`
32. `DriverHasCircuitExperience`
33. `ConstructorCircuitAvgFinish`
34. `TeammateGridDelta`
35. `SeasonProgress`
36. `RacesBeforeEvent`
37. `SeasonPhase_Early`
38. `SeasonPhase_Late`
39. `DriverSeasonsActive`
40. `HasSprint`
41. `SprintPosition_Cleaned`
42. `SprintPoints_Cleaned`

### Categorical Features (4 Features)
1. `CanonicalTeam` (Standardized constructor lineage, 10 categories)
2. `TeamId` (FastF1 constructor identifier, 13 categories)
3. `DriverId` (Stable driver identifier, 41 categories)
4. `EventName` (Grand Prix venue, 24 categories)

---

## 7. Deliverables Summary

| Artifact | Path | Description |
| :--- | :--- | :--- |
| **Feature Engineering Pipeline** | [src/feature_engineering.py](file:///e:/OneDrive/Desktop/f1-race-replay-main/src/feature_engineering.py) | Full modular pipeline computing shift-1 historical features |
| **Feature Selection Module** | [src/feature_selection.py](file:///e:/OneDrive/Desktop/f1-race-replay-main/src/feature_selection.py) | Correlation, mutual info, importance screening, and dictionary |
| **Leakage Validation Module** | [src/leakage_validation.py](file:///e:/OneDrive/Desktop/f1-race-replay-main/src/leakage_validation.py) | Automated temporal leakage tests and permutation checks |
| **Master Engineered Dataset** | `data/processed/engineered_features.csv` | Full dataset across 2018–2025 (3,418 rows, 93 columns) |
| **Training Feature Split** | `data/processed/train_features.csv` | 2018–2023 training partition (2,460 rows) |
| **Validation Feature Split** | `data/processed/val_features.csv` | 2024 validation partition (479 rows) |
| **Testing Feature Split** | `data/processed/test_features.csv` | 2025 testing partition (479 rows, untouched) |
| **Feature Dictionary** | `data/processed/feature_dictionary.csv` | Comprehensive documentation across all 54 evaluated features |
| **Unit Test Suite** | `tests/test_feature_engineering.py` & `tests/test_temporal_leakage.py` | 10 unit tests passing cleanly in pytest |
| **Jupyter Notebook** | [notebooks/05_Feature_Engineering_Selection.ipynb](file:///e:/OneDrive/Desktop/f1-race-replay-main/notebooks/05_Feature_Engineering_Selection.ipynb) | Complete 19-section interactive notebook (35 cells, executed) |
| **Engineering Report** | [reports/phase_5_feature_engineering_report.md](file:///e:/OneDrive/Desktop/f1-race-replay-main/reports/phase_5_feature_engineering_report.md) | Formal Phase 5 certification report |

---

## 8. Phase Sign-Off & Transition to Phase 6

**Sign-off:**  
Syed Burhan Hussain Shah (25-2518) & Aryaan Taimur Saeed (25k-2540), Data Science Undergrads  
*Phase 5 Feature Engineering & Feature Selection — APPROVED & CERTIFIED*
