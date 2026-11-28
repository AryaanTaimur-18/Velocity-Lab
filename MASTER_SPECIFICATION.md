# F1 Racing Analytics & Prediction System — Master Specification

## Project Overview

This project extends the F1 Race Replay application with a data-driven analytics and prediction system. The ultimate goal is to predict a driver's **final Grand Prix finishing position (1–20)** using only information available **before the race begins**.

## Prediction Target

- **Variable:** `FinalPosition`
- **Definition:** The driver's actual finishing position in the Grand Prix, as recorded in the official race results.
- **Rules:**
  - Use official race results and finishing order.
  - Preserve valid classified finishing positions.
  - Retain valid finishing-order information for retired drivers where available.
  - Keep DNF as an analysis-only indicator — do NOT convert DNF into an arbitrary numerical position.
  - Do NOT introduce podium classification as a prediction target.

## Data Scope

- **Seasons:** 2018 through 2025 (inclusive).
- **Sessions:** Qualifying, Sprint (where applicable), Race.
- **Source:** FastF1 Python library.

## Data Leakage Prevention (Critical)

The model must only use information available **before the race begins**. The following must NOT be used as input features:

- Final race position (this is the target only)
- Race lap times
- Fastest race lap
- Race pace
- Pit-stop information from the race
- Post-race points
- Any information generated during or after the race

Historical performance features must only use information from **previous** races.

## Grid Position vs Qualifying Position

- `GridPosition`: The actual race starting grid position from the race results.
- `QualifyingPosition`: The position achieved in qualifying.
- These are **different variables** — grid penalties, steward decisions, and other circumstances can alter the starting grid.
- Do NOT automatically substitute qualifying position for grid position.

## Raw Data Schema

Each record in the raw dataset represents one driver's participation in one Grand Prix event:

| Field | Description |
|-------|-------------|
| Season | Year of the season (2018–2025) |
| Round | Round number within the season |
| EventName | Name of the Grand Prix |
| EventDate | Date of the race |
| DriverNumber | Car number |
| DriverCode | 3-letter driver abbreviation |
| DriverFullName | Driver's full name |
| TeamName | Constructor/team name |
| GridPosition | Actual starting grid position |
| QualifyingPosition | Position achieved in qualifying |
| Q1Time | Q1 lap time (if available) |
| Q2Time | Q2 lap time (if available) |
| Q3Time | Q3 lap time (if available) |
| FinalPosition | Race finishing position (TARGET) |
| Status | Race finish status (Finished, +1 Lap, Retired, etc.) |
| DNF | Boolean indicator for Did Not Finish |
| Points | Points scored in the race |
| Time | Finishing time or gap to leader |
| SprintPosition | Sprint race position (if applicable) |
| SprintPoints | Sprint race points (if applicable) |

## Project Phases

1. **Phase 1:** Project Setup and Planning ✅
2. **Phase 2:** FastF1 Data Collection ✅
3. **Phase 3:** Data Cleaning and Preprocessing ✅
4. **Phase 4:** Exploratory Data Analysis (EDA) ✅
5. **Phase 5:** Feature Engineering & Selection ✅
6. **Phase 6:** Model Development ✅
7. **Phase 7:** Evaluation and Reporting ✅
8. **Phase 8:** Streamlit Dashboard & Deployment ✅
9. **Phase 9:** Project Cleanup & Code Quality Audit ✅

## Output Structure

```
app/
├── Home.py                      # Main landing page & executive summary
├── pages/
│   ├── 1_Historical_Analytics.py # Interactive multi-season analytics
│   ├── 2_Race_Predictions.py    # Pre-race prediction engine
│   ├── 3_Model_Performance.py   # Final test evaluation diagnostics
│   └── 4_Model_Explainability.py # Permutation importance & SHAP
├── components/                  # Plotly interactive chart components
├── utils/                       # Cached loaders & prediction engine
└── assets/                      # Dark motorsport-inspired CSS theme
models/
├── candidate_model.pkl          # Serialized candidate pipeline (Ridge_Tuned, 2018–2023)
├── candidate_model_metadata.json # Candidate schema & evaluation metadata
└── final_model/
    └── final_pipeline.pkl       # Serialized production pipeline (Ridge_Tuned, 2018–2024)
data/
├── raw/           # Unprocessed data from FastF1 (2018–2025)
│   ├── f1_historical_data_2018_2025.csv
│   ├── race_results.csv
│   ├── qualifying_results.csv
│   ├── sprint_results.csv
│   ├── events.csv
│   └── event_schedules_2018_2025.csv
├── interim/       # Cleaned intermediate analytical data
│   └── cleaned_f1_data.csv
├── processed/     # Chronologically partitioned modeling data
│   ├── train.csv          # 2018–2023 (2,460 rows)
│   ├── val.csv            # 2024 (479 rows)
│   ├── test.csv           # 2025 (479 rows, held untouched)
│   └── data_dictionary.csv # 41-feature data specification
└── cache/         # FastF1 API cache
```
