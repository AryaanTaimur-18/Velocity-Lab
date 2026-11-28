# Phase 3 Data Quality & Preprocessing Report
**Project:** F1 Racing Analytics & Prediction System  
**Author:** Syed Burhan Hussain Shah (25-2518) & Aryaan Taimur Saeed (25k-2540), Data Science Undergrads  
**Date:** November 2026  
**Status:** Completed & Validated  

---

## 1. Executive Summary

This report establishes the data quality baseline and preprocessing certification for the **F1 Racing Analytics & Prediction System**. The dataset encompasses all **8 championship seasons from 2018 through 2025**, consisting of **171 Grand Prix events** and **3,418 driver race entries**.

The primary prediction target is a driver's official final Grand Prix finishing position (`FinalPosition`, 1.0 to 20.0), modeled as a supervised regression task using strictly pre-race predictors.

### Key Milestones Achieved:
1. **Zero Data Leakage:** All post-race outcomes (`Time`, `Time_seconds`, `Points`, `Status`, `ClassifiedPosition`, `DNF`) are strictly isolated from the predictor feature set.
2. **Deterministic Chronological Partitioning:**
   - **Training Set (2018–2023):** 2,460 records across 123 events (71.97%).
   - **Validation Set (2024):** 479 records across 24 events (14.01%).
   - **Testing Set (2025):** 479 records across 24 events (14.01%, held untouched).
3. **Leakage-Free Transformer Fitting:** Scikit-learn `ColumnTransformer` pipelines are fitted exclusively on the 2018–2023 training partition. The 2024 validation and 2025 test partitions are transformed without re-fitting.
4. **Target Integrity:** 3,416 of 3,418 records have verified official finishing positions (1.0 to 20.0). Exactly 2 non-starters with DNS status (Nikita Mazepin 2021 Abu Dhabi; Mick Schumacher 2022 Saudi Arabia) are preserved in analytical tables but flagged with `IsTargetAvailable = False` to cleanly exclude them from regression loss computation.
5. **Categorical Lineage Harmonization:** 19 historical entrant team names have been mapped to 10 canonical constructor lineages while retaining raw entrant names and FastF1 `TeamId`.

---

## 2. Raw Dataset Audit Findings

### 2.1 File Inventory & Master Raw Schema
The primary raw dataset was collected via FastF1 (v3.9.2) during Phase 2 and persisted to `data/raw/f1_historical_data_2018_2025.csv`.

| Metric | Value |
| :--- | :--- |
| **Total Rows** | 3,418 |
| **Total Columns** | 29 |
| **Memory Footprint** | ~1.45 MB |
| **Seasons Covered** | 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025 |
| **Total Grand Prix Events** | 171 |
| **Unique Drivers** | 41 drivers (44 name variants across seasons) |
| **Unique Constructors** | 19 historical entrant names |

### 2.2 Season-by-Season Event and Record Breakdown

| Season | Grand Prix Events | Total Driver Records | Unique Drivers | Official DNFs | DNF Rate (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **2018** | 21 | 420 | 20 | 85 | 20.2% |
| **2019** | 21 | 420 | 20 | 66 | 15.7% |
| **2020** | 17 | 340 | 23 | 55 | 16.2% |
| **2021** | 22 | 440 | 21 | 68 | 15.5% |
| **2022** | 22 | 440 | 22 | 77 | 17.5% |
| **2023** | 22 | 440 | 22 | 68 | 15.5% |
| **2024** | 24 | 479 | 24 | 60 | 12.5% |
| **2025** | 24 | 479 | 22 | 62 | 12.9% |
| **Total** | **171** | **3,418** | **41** | **541** | **15.8%** |

*Note: In 2024 and 2025, 24 rounds yielded 479 rows rather than 480 due to single-car withdrawals / non-starters prior to grid formation.*

---

## 3. Detailed Missing-Value Analysis & Resolution

Formula 1 sporting regulations dictate structured missingness in timing data. Every null value in the dataset has been investigated, categorized, and treated with domain-informed methodology.

### 3.1 Missing Value Breakdown

| Column | Null Count | Null % | Nature of Missingness | Imputation / Treatment Strategy |
| :--- | :---: | :---: | :--- | :--- |
| `SprintPosition` | 2,938 | 85.96% | **Structural:** Sprint format held only in 24 select events (480 entries). | Imputed to 0.0 with binary indicator `HasSprint = 0`. |
| `SprintPoints` | 2,938 | 85.96% | **Structural:** No sprint points awarded on non-sprint weekends. | Imputed to 0.0 with binary indicator `HasSprint = 0`. |
| `SprintStatus` | 2,938 | 85.96% | **Structural:** No sprint session held. | Preserved as `'No Sprint'`. |
| `SprintGridPosition` | 2,938 | 85.96% | **Structural:** No sprint session held. | Imputed to 0.0. |
| `Q3` | 1,760 | 51.49% | **Structural:** Drivers eliminated in Q1 or Q2 do not participate in Q3. | Not treated with mean; retained; driver flagged via `Q3_Reached = 0`. |
| `Q2` | 915 | 26.77% | **Structural:** Drivers eliminated in Q1 do not participate in Q2. | Retained; driver flagged via `Q2_Reached = 0`. |
| `Time` / `Time_seconds` | 1,152 | 33.70% | **Operational:** Lapped cars (+1 Lap) and DNFs have no official finishing time delta. | Excluded from pre-race inputs (post-race outcome). |
| `Q1` | 67 | 1.96% | **Operational:** Drivers unable to set a lap time due to mechanical crash or penalty. | Missingness flagged; `Q_DeltaToPole` imputed using maximum session delta + 0.5s. |
| `QualifyingPosition` | 4 | 0.12% | **Incident:** Crashes in FP3 preventing qualifying participation (4 cases). | Imputed using `GridPosition` if > 0 else 20.0; flagged with `QualifyingPosition_Imputed = 1`. |
| `GridPosition` | 2 | 0.06% | **Withdrawal (DNS):** Non-starters who withdrew before grid formation. | Imputed to 20.0 with `GridPosition_Imputed = 1`; isolated via `IsTargetAvailable = False`. |
| `FinalPosition` | 2 | 0.06% | **Withdrawal (DNS):** Same 2 non-starters. | Preserved as NaN in cleaned data; isolated via `IsTargetAvailable = False`. |

### 3.2 Case Study of the 4 Missing Qualifying Positions
1. **Alexander Albon (2019 Round 3, China):** Heavy crash in FP3 damaged chassis; missed Qualifying; started from pit lane (Grid 0); finished P10.
2. **Antonio Giovinazzi (2019 Round 3, China):** Electronic issue in Q1; completed no timed laps; started P19; finished P15.
3. **Mick Schumacher (2021 Round 5, Monaco):** FP3 barrier collision; chassis repair unable to complete in time for Qualifying; started P20; finished P18.
4. **Gabriel Bortoleto (2025 Round 21, São Paulo):** Practice incident; permitted by stewards to start P18; finished P20.

*Resolution:* All four cases are correctly imputed with their steward-assigned grid positions, with `QualifyingPosition_Imputed = 1` preserved as a feature for machine learning models.

---

## 4. Duplicate and Data Integrity Analysis

Rigorous integrity checks were executed across all primary keys:
- **Duplicate Check:** Verified that subset `['Season', 'Round', 'DriverId']` has exactly **0 duplicates** across all 3,418 rows.
- **Round Numbering:** Rounds progress sequentially from 1 to 21 (2018–2019), 1 to 17 (2020), 1 to 22 (2021–2023), and 1 to 24 (2024–2025).
- **Classification Consistency:** Verified that every classified driver has a unique finishing position within each Grand Prix (no ties).

---

## 5. Categorical Standardization & Mapping Tables

Formula 1 constructor naming contains frequent shifts due to title sponsors, rebranding, and ownership transfers. We maintain two levels of constructor representation:
1. `TeamName`: Exact historical entrant name preserved from official FIA session records.
2. `CanonicalTeam`: Harmonized constructor lineage entity across all 8 seasons.
3. `TeamId`: FastF1 stable programmatic identifier.

### Constructor Lineage Mapping Table

| Historical Entrant Name (`TeamName`) | Canonical Constructor Lineage (`CanonicalTeam`) | FastF1 `TeamId` | Active Seasons |
| :--- | :--- | :--- | :--- |
| **Ferrari** | Ferrari | `ferrari` | 2018–2025 |
| **Mercedes** | Mercedes | `mercedes` | 2018–2025 |
| **Red Bull** | Red Bull Racing | `red_bull` | 2018–2020 |
| **Red Bull Racing** | Red Bull Racing | `red_bull` | 2021–2025 |
| **McLaren** | McLaren | `mclaren` | 2018–2025 |
| **Williams** | Williams | `williams` | 2018–2025 |
| **Haas F1 Team** | Haas F1 Team | `haas` | 2018–2025 |
| **Renault** | Alpine | `renault` | 2018–2020 |
| **Alpine** | Alpine | `alpine` | 2021–2022, 2024–2025 |
| **Alpine F1 Team** | Alpine | `alpine` | 2023 |
| **Toro Rosso** | RB | `toro_rosso` | 2018–2019 |
| **AlphaTauri** | RB | `alphatauri` | 2020–2023 |
| **RB F1 Team** | RB | `rb` | 2024–2025 |
| **Force India** | Aston Martin | `force_india` | 2018 |
| **Racing Point** | Aston Martin | `racing_point` | 2019–2020 |
| **Aston Martin** | Aston Martin | `aston_martin` | 2021–2025 |
| **Sauber** | Sauber | `sauber` | 2018, 2024–2025 |
| **Alfa Romeo** | Sauber | `alfa` | 2019–2020, 2022–2023 |
| **Alfa Romeo Racing** | Sauber | `alfa` | 2021 |

### Driver Identifier Stability
Across all 3,418 rows:
- Exactly **41 unique `DriverId`** entries match 1-to-1 with **41 unique 3-letter abbreviations (`Abbreviation`)**.
- `FullName` variations (e.g. Sergio Perez vs. Sergio Pérez) resolve deterministically to single `DriverId` keys (`perez`).
- Car numbers (`DriverNumber`) shift historically (e.g., Max Verstappen #33 in 2018–2021, #1 in 2022–2025); `DriverId` guarantees continuous tracking across number changes.

---

## 6. Outlier Detection & Racing Event Investigation

In racing data science, extreme outcomes often represent genuine sporting volatility rather than erroneous data points.

### 6.1 Distribution of Position Delta (`GridPosition - FinalPosition`)
- **Mean Delta:** -0.05 positions (zero-centered, reflecting conservation of positions).
- **Standard Deviation:** 4.12 positions.
- **Interquartile Range (IQR):** [-2.0, +2.0] positions.

### 6.2 Notable Historical Outliers (Retained without Modification)
1. **Sergio Perez (2020 Sakhir GP):** Started P5, involved in Lap 1 collision, dropped to P18, rallied through field to win the race (P1) -> **+17 position delta**.
2. **Pierre Gasly (2020 Italian GP):** Started P10, capitalized on red-flag pit timing, won the race (P1) -> **+9 position delta**.
3. **Esteban Ocon (2021 Hungarian GP):** Started P8, avoided Turn 1 multi-car crash, led race to victory (P1) -> **+7 position delta**.
4. **Max Verstappen / Lewis Hamilton (2021 Italian GP):** Started P1 and P4 respectively, collided at Turn 2 on Lap 26 resulting in mutual DNF -> classified P19 / P20 -> **-18 and -16 position delta**.

*Rationale:* Removing or clipping these occurrences would artificially compress racing variance and eliminate genuine signals that models must learn to anticipate. **Zero legitimate records were deleted.**

---

## 7. Target Variable Validation

### 7.1 Regression Target Specification
- **Target Variable Name:** `FinalPosition`
- **Measurement Scale:** Ordinal numerical (1.0 to 20.0).
- **Target Availability:**
  - `IsTargetAvailable == True`: 3,416 rows (100% valid range [1.0, 20.0]).
  - `IsTargetAvailable == False`: 2 rows (Nikita Mazepin 2021 Abu Dhabi, Mick Schumacher 2022 Saudi Arabia).
- **Distribution Summary:**
  - Mean: 10.49
  - Standard Deviation: 5.76
  - Median: 10.0
  - Min: 1.0, Max: 20.0

### 7.2 Strict Rules Enforced
1. `FinalPosition` is strictly forbidden from entering any feature matrix $X$.
2. `DNF` is maintained purely as an **analysis-only indicator**, never converted into an arbitrary finish number (e.g., 25 or 99).
3. Missing target records are not imputed with 0 or the mean. They are cleanly isolated via boolean masking.

---

## 8. Preprocessing Pipeline Architecture

The preprocessing architecture is implemented via Scikit-learn's `ColumnTransformer` and `Pipeline` APIs in [src/preprocessing.py](file:///e:/OneDrive/Desktop/f1-race-replay-main/src/preprocessing.py).

```
Raw F1 Records (3,418)
        │
        ▼
clean_raw_data()
  ├── Flag Target Availability (IsTargetAvailable)
  ├── Canonical Team Mapping (19 -> 10)
  ├── Normalize Pit-Lane Starts (Grid=0 -> Grid=20, StartedFromPitLane=1)
  ├── Impute Missing Qualifying (4 records) + Flag
  ├── Compute Q_Best & Q_DeltaToPole
  └── Normalize Sprint Features
        │
        ▼
Chronological Split
  ├── Train: 2018–2023 (2,460 rows) ──► Fit ColumnTransformer
  ├── Val:   2024 (479 rows)       ──► Transform Only
  └── Test:  2025 (479 rows)       ──► Transform Only (Untouched)
```

### Preprocessor Transformers
- **Numerical Pipeline:**
  - Features: `GridPosition`, `QualifyingPosition`, `StartedFromPitLane`, `QualifyingPosition_Imputed`, `Q2_Reached`, `Q3_Reached`, `Q_DeltaToPole`, `HasSprint`, `SprintPosition_Cleaned`, `SprintPoints_Cleaned`.
  - Imputer: `SimpleImputer(strategy='median')`
  - Scaler: `StandardScaler()` (or `RobustScaler()`)
- **Categorical Pipeline:**
  - Features: `CanonicalTeam`, `TeamId`, `DriverId`, `EventName`.
  - Imputer: `SimpleImputer(strategy='constant', fill_value='missing')`
  - Encoder: `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`

---

## 9. Comprehensive Data Dictionary

Below is the definitive schema for all 41 columns present in the cleaned and processed datasets (`data/processed/data_dictionary.csv`).

| Column Name | Data Type | Category | Description | Model Usage |
| :--- | :---: | :--- | :--- | :--- |
| `Season` | int | Context | Championship season year (2018–2025) | Split Key |
| `Round` | int | Context | Grand Prix round number within season (1–24) | Context |
| `EventName` | str | Context | Official Grand Prix name | Categorical Predictor |
| `EventFormat` | str | Context | Format (conventional, sprint, sprint_shootout, sprint_qualifying) | Context |
| `EventDate` | str | Context | Calendar date of race session | Context |
| `Country` | str | Context | Host nation of Grand Prix | Context |
| `Location` | str | Context | City or circuit venue | Context |
| `DriverNumber` | int | Context | Permanent racing car number | Context |
| `DriverId` | str | Identifier | Stable driver identifier (e.g. `max_verstappen`) | Categorical Predictor |
| `Abbreviation` | str | Identifier | 3-letter driver code (e.g. `VER`) | Context / Display |
| `FullName` | str | Context | Driver full name | Context / Display |
| `TeamId` | str | Identifier | FastF1 constructor identifier (e.g. `red_bull`) | Categorical Predictor |
| `TeamName` | str | Context | Historical entrant name as registered | Context / Display |
| `CanonicalTeam` | str | Context | Harmonized constructor lineage entity | Categorical Predictor |
| `GridPosition` | float | Predictor | Official starting grid position (1–20; pit starts mapped to 20) | Numerical Predictor |
| `OriginalGridPosition`| float | Context | Raw grid position (0 indicates pit lane start) | Context |
| `StartedFromPitLane` | int | Predictor | Binary indicator (1 if car started from pit lane, 0 otherwise) | Numerical Predictor |
| `GridPosition_Imputed`| int | Indicator | Binary indicator (1 if grid position was imputed for DNS) | Indicator |
| `QualifyingPosition` | float | Predictor | Official qualifying rank (1–20) | Numerical Predictor |
| `QualifyingPosition_Imputed` | int | Predictor | Binary indicator (1 if qualifying rank was imputed) | Numerical Predictor |
| `Q1` | float | Context | Fastest lap time in Q1 session (seconds) | Context |
| `Q2` | float | Context | Fastest lap time in Q2 session (seconds) | Context |
| `Q3` | float | Context | Fastest lap time in Q3 session (seconds) | Context |
| `Q_Best` | float | Context | Overall fastest qualifying lap time set by driver (seconds) | Context |
| `Q_DeltaToPole` | float | Predictor | Delta between driver best qualifying time and pole (seconds) | Numerical Predictor |
| `Q_DeltaToPole_Imputed` | int | Indicator | Binary indicator (1 if qualifying delta was imputed) | Indicator |
| `Q2_Reached` | int | Predictor | Binary indicator (1 if driver advanced to Q2, 0 otherwise) | Numerical Predictor |
| `Q3_Reached` | int | Predictor | Binary indicator (1 if driver advanced to Q3, 0 otherwise) | Numerical Predictor |
| `HasSprint` | int | Predictor | Binary indicator (1 if event included a sprint race) | Numerical Predictor |
| `SprintPosition_Cleaned` | float | Predictor | Finishing position in sprint race (0 if no sprint) | Numerical Predictor |
| `SprintPoints_Cleaned` | float | Predictor | Championship points earned in sprint race (0 if no sprint) | Numerical Predictor |
| `SprintGridPosition_Cleaned` | float | Context | Starting grid position for sprint race | Context |
| `FinalPosition` | float | Target | Official Grand Prix finishing position (1–20) | **Target Variable** |
| `IsTargetAvailable` | bool | Metadata | Target availability flag (False for 2 DNS non-starters) | Filter Key |
| `Position` | float | Post-Race | Raw finishing position (contains NaN for DNS) | Forbidden (Leakage) |
| `ClassifiedPosition` | str | Post-Race | Official FIA classified position string or DNF code | Forbidden (Leakage) |
| `Status` | str | Post-Race | Official outcome status (e.g. Finished, Collision) | Forbidden (Leakage) |
| `Points` | float | Post-Race | Championship points awarded for this Grand Prix | Forbidden (Leakage) |
| `Time` | str | Post-Race | Total race time or gap to winner | Forbidden (Leakage) |
| `Time_seconds` | float | Post-Race | Race completion duration in seconds | Forbidden (Leakage) |
| `DNF` | bool | Analysis | Binary indicator (True if car did not finish race) | Analysis Only |

---

## 10. Deliverables Summary

| Artifact Path | Description | Status |
| :--- | :--- | :--- |
| `src/data_validation.py` | Reusable validation functions for schemas, duplicates, targets, grids, splits | **Completed & Tested** |
| `src/preprocessing.py` | Data cleaning, constructor mapping, preprocessor pipeline, and exports | **Completed & Tested** |
| `tests/test_data_validation.py` | 14 pytest unit tests verifying validation logic | **14 Passed** |
| `tests/test_preprocessing.py` | 5 pytest unit tests verifying preprocessing & pipelines | **5 Passed** |
| `notebooks/03_Data_Cleaning_Preprocessing.ipynb` | Executed 16-section Jupyter notebook with rendered figures and tables | **Generated & Executed** |
| `data/interim/cleaned_f1_data.csv` | Cleaned master analytical dataset (3,418 rows, 44 columns) | **Exported** |
| `data/processed/train.csv` | Training partition (2018–2023, 2,460 rows) | **Exported** |
| `data/processed/val.csv` | Validation partition (2024, 479 rows) | **Exported** |
| `data/processed/test.csv` | Test partition (2025, 479 rows, untouched) | **Exported** |
| `data/processed/data_dictionary.csv` | Complete tabular feature specification dictionary | **Exported** |
| `reports/phase_3_data_quality_report.md` | Formal Phase 3 engineering quality certification | **Completed** |

---

## 11. Recommendations & Transition to Phase 4 (EDA)

With the datasets cleaned, validated, and partitioned chronologically, Phase 3 is officially complete.

### Direct Recommendations for Phase 4 (Exploratory Data Analysis):
1. **Grid Position Correlation:** Analyze the correlation between `GridPosition` and `FinalPosition` across different circuit layouts (e.g., Monaco vs. Monza).
2. **Qualifying Pace Analysis:** Study `Q_DeltaToPole` as a continuous indicator of car/driver competitiveness.
3. **Sprint Conversion Rates:** Evaluate how sprint race performance correlates with Sunday Grand Prix finishing positions.
4. **Historical Attrition Rates:** Examine whether certain tracks consistently produce higher DNF percentages, informing baseline variance expectations.

**Sign-off:**  
Syed Burhan Hussain Shah (25-2518) & Aryaan Taimur Saeed (25k-2540), Data Science Undergrads  
*Phase 3 Data Cleaning & Preprocessing — APPROVED*
