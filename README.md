# Velocity Lab — F1 Racing Analytics & Prediction System 🏎️ 🏁

> An end-to-end Formula 1 machine learning, telemetry analytics, and interactive race replay platform predicting Grand Prix finishing positions (1–20) using strictly pre-race intelligence, paired with a 2D physics-based race replay engine.

![Streamlit Application](https://img.shields.io/badge/Streamlit-1.60-red.svg)
![Python](https://img.shields.io/badge/Python-3.14-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9-orange.svg)
![Pytest](https://img.shields.io/badge/Tests-140%20Passed-brightgreen.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 👥 Authors & Contributors

Developed and maintained by:
- **Syed Burhan Hussain Shah** (25k-2518) — Data Science Undergrad
- **Aryaan Taimur Saeed** (25k-2540) — Data Science Undergrad

See [contributors.md](./contributors.md) for project attribution.

---

## 🌟 Quickstart: Two Ways to Run

This repository contains two integrated systems:
1. **Interactive Streamlit Analytics & Prediction Dashboard** (Machine Learning & Telemetry Analytics)
2. **Arcade & PySide6 Race Replay System** (2D Track Simulation & Live Telemetry Stream)

### 1. Launch the Streamlit Analytics Dashboard
```bash
streamlit run app/Home.py
```
*Access in browser at: `http://localhost:8501`*

### 2. Predict Any Upcoming / Hypothetical Race via CLI
```bash
# Interactive mode (prompts for season, round, driver, team, grid position)
python scripts/predict_upcoming_race.py

# Direct command-line execution
python scripts/predict_upcoming_race.py --driver LEC --team ferrari --grid 4 --event Monaco --year 2026
```

### 3. Launch the 2D Telemetry Race Replay System
```bash
# Launch via Graphical Session Selection Menu
python main.py

# Launch via Terminal CLI Selection Menu
python main.py --cli

# Directly replay a specific Grand Prix (e.g. 2025 Round 12)
python main.py --viewer --year 2025 --round 12
```

---

## 📊 Certified Performance Benchmark (2025 Test Partition)

Evaluated across all 24 Grand Prix events of the untouched 2025 championship season ($N = 476$ valid starts) with **zero data leakage**:

| Model & Strategy | Training Partition | Test MAE | Test RMSE | Test $R^2$ | Within $\pm 2$ Acc | Within $\pm 3$ Acc | Lift vs Naive |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Ridge_Production_Final` (Rounded)** | **2018–2024** | **3.2647** | **4.1983** | **0.4620** | **44.54%** | **64.08%** | **+34.2%** |
| **`Ridge_Production_Final` (Clipped)** | **2018–2024** | **3.2866** | **4.2106** | **0.4589** | **35.71%** | **54.83%** | **+33.8%** |
| **GridPosition Baseline** | Pre-Race Grid | 3.3466 | 4.8066 | 0.2949 | 52.94% | 63.87% | +32.5% |
| **DummyMean Baseline** | 2018–2023 | 4.9620 | 5.7244 | -0.0001 | 20.17% | 30.25% | Baseline (0.0%) |

### 💡 The "DNF Tax" Empirical Discovery
- **Finished Races Only ($N=419$, 88% of grid):** **MAE = 2.7158 positions** (Median Absolute Error: **2.34 positions**).
- **The DNF Tax ($N=57$, 12% of grid):** **MAE = 7.4830 positions**. Unpredictable in-race mechanical failures, lap-1 collisions, and steward penalties account for the vast majority of residual error and cannot be known prior to race start.

---

## 🏗️ End-to-End Methodology & Architecture Across All 9 Phases

| Phase | Milestone | Deliverables & Artifacts | Status |
| :---: | :--- | :--- | :---: |
| **Phase 1** | Project Setup & Planning | Repository structure, environments, [MASTER_SPECIFICATION.md](./MASTER_SPECIFICATION.md) | ✅ Complete |
| **Phase 2** | FastF1 Data Collection | 8 seasons (2018–2025), 171 events, raw telemetry cache (`data/raw/`) | ✅ Complete |
| **Phase 3** | Data Cleaning & Lineage | DNS/pit starts handled, 19 constructors unified into 10 canonical lineages (`data/interim/`) | ✅ Complete |
| **Phase 4** | Exploratory Data Analysis | 5 statistical hypothesis tests, grid conversion curves, circuit volatility (`notebooks/04...`) | ✅ Complete |
| **Phase 5** | Feature Engineering & Selection | 46 pre-race features, strict shift-1 zero-leakage validation (`data/processed/`) | ✅ Complete |
| **Phase 6** | ML Benchmarking & Tuning | 8 model families compared, 5-fold temporal expanding CV; tuned Ridge (`models/`) | ✅ Complete |
| **Phase 7** | Final Test Evaluation & SHAP | Unblinded 2025 test set ($N=476$); confirmed 33.8% error reduction, SHAP insights (`reports/`) | ✅ Complete |
| **Phase 8** | Streamlit App & Deployment | Multi-page interactive dashboard, future predictor, Model Card (`app/`, `reports/`) | ✅ Complete |
| **Phase 9** | Code Quality Audit & Testing | PEP 8 / Ruff formatting, 140 regression tests, zero dead code (`tests/`, `reports/`) | ✅ Complete |

---

## 🖥️ Streamlit Analytics Dashboard Overview

The dashboard (`app/Home.py`) provides 5 dedicated modules:

1. **🏁 Home / Pit Wall Overview (`app/Home.py`):**
   - Executive scope: 8 Formula 1 seasons (2018–2025), 171 events, 3,418 driver entries.
   - Live certified 2025 test metrics (MAE 3.28, RMSE 4.21, $R^2$ 0.459, $\pm 3$ Acc 64.1%).
   - Chronological partition overview and methodology cards across all 8 phases.

2. **📈 Historical Analytics (`app/pages/1_Historical_Analytics.py`):**
   - Deep-dive into historical race results, qualifying-to-grid conversions, and finishing patterns.
   - Driver career trajectories and head-to-head teammate comparisons.
   - Constructor variance analysis (Kruskal-Wallis $H = 873.5$) and circuit volatility profiles.

3. **🔮 Race Predictions (`app/pages/2_Race_Predictions.py`):**
   - **Tab 1: Predict Upcoming / Custom Race:** Interactive scenario simulator for upcoming rounds (e.g. 2026 season) or custom hypothetical configurations. Select any driver, team, circuit, and starting grid spot to obtain instant predictions with baseline comparisons.
   - **Tab 2: Full Grand Prix Grid Replay:** Select any historical race from 2018 to 2025 to run predictions across all 20 drivers simultaneously. Includes interactive slope charts (`GridPosition` vs. `PredictedPosition` vs. `ActualFinish`) and driver deep-dive cards.

4. **🎯 Model Performance (`app/pages/3_Model_Performance.py`):**
   - Certified 2025 test partition diagnostics ($N = 476$).
   - Interactive Actual vs. Predicted scatter plots with perfect prediction reference line.
   - Residual distribution histogram and Gaussian kernel density estimation.
   - Breakdown of performance across starting grid tiers (Front Row, Top 6, Midfield, Backmarkers).
   - Detailed empirical quantification of the DNF Tax.

5. **🔍 Model Explainability (`app/pages/4_Model_Explainability.py`):**
   - Permutation Feature Importance ranking across all 46 input variables.
   - Standardized Ridge regression directional weights ($\beta$ coefficients).
   - Granular driver-level case studies illustrating how starting grid, qualifying pace ratio, teammate delta, and rolling team form combine to produce the prediction.

---

## 🏎️ Interactive 2D Telemetry Race Replay Engine

The application includes an Arcade-powered 2D track replay engine with live telemetry and simulated Safety Car:

![Race Replay Preview](./resources/preview.png)

### Key Replay Features
- **2D Track Replay:** Real-time driver positions mapped onto official circuit geometry.
- **Simulated Safety Car:** Automatically deploys during caution periods (track status code `4`) with 3 animated phases: Deploying from pit lane, On-Track leading the field, and Returning to pits.
- **Insights Menu:** Floating PySide6 menu for launching telemetry analysis tools in sync with the replay.
- **Leaderboard & HUD:** Real-time driver positions, tyre compounds, lap counters, race clock, and "OUT" flags for retirements.
- **Session Types:** Full Grand Prix races, Sprint races, Qualifying sessions, and Practice sessions (FP1, FP2, FP3).

### Replay Controls
| Key | Action |
| :--- | :--- |
| **SPACE** | Pause / Resume replay |
| **← / →** | Rewind / Fast Forward |
| **↑ / ↓** | Adjust playback speed (0.1x to 256x) |
| **1 – 4** | Direct playback speed presets (0.5x, 1x, 2x, 4x) |
| **R** | Restart replay from lap 1 |
| **D** | Toggle DRS Zone display |
| **B** | Toggle progress bar |
| **L** | Toggle driver labels on track |
| **I** | Toggle session info banner |
| **C** | Toggle Drivers' Championship live standings |
| **A** | Toggle Constructors' Championship live standings |
| **H** | Open controls help dialog |
| **ESC** | Close window |
| **Click / Shift-Click** | Select single or multiple drivers for focused telemetry |

---

## 🗂️ Project Directory Structure

```
f1-race-replay-main/
├── app/                              # Streamlit Analytics & Prediction Dashboard
│   ├── Home.py                       # Dashboard entry point & executive overview
│   ├── assets/                       # UI stylesheets (styles.css)
│   ├── components/                   # Plotly visualization components (charts.py)
│   ├── pages/                        # Multi-page dashboard modules
│   │   ├── 1_Historical_Analytics.py # Historical telemetry & circuit volatility
│   │   ├── 2_Race_Predictions.py     # Upcoming race simulator & historical grid replay
│   │   ├── 3_Model_Performance.py    # Certified 2025 test benchmarks & residual diagnostics
│   │   └── 4_Model_Explainability.py # Permutation importance & SHAP case studies
│   └── utils/                        # Data loaders, formatters, and future predictor engine
│       ├── data_loader.py            # Cached Parquet feature loading
│       ├── formatting.py             # UI metrics and layout formatters
│       ├── future_predictor.py       # Pre-race predictor engine for hypothetical races
│       ├── model_loader.py           # Finalized production pipeline deserializer
│       └── prediction_engine.py      # Historical event prediction generator
│
├── data/                             # Chronological partitioned data pipeline
│   ├── cache/                        # FastF1 SQLite HTTP cache
│   ├── raw/                          # 8 seasons of raw CSV extracts (2018–2025)
│   │   ├── f1_historical_data_2018_2025.csv  # Unified master raw dataset
│   │   ├── events.csv                # Official championship calendar
│   │   ├── qualifying_results.csv    # Q1, Q2, Q3 lap times and ranks
│   │   ├── race_results.csv          # Race finishes, classifications, and points
│   │   ├── sprint_results.csv        # Sprint finishes and grid positions
│   │   └── seasons/                  # Per-season intermediate checkpoint CSVs
│   ├── interim/                      # Cleaned and harmonized datasets
│   │   ├── cleaned_race_data.parquet # Canonical constructor mappings & DNS handling
│   │   ├── cleaning_metadata.json    # Pipeline metadata & schema definitions
│   │   └── team_lineage_mapping.json # 19 constructor names mapped to 10 lineages
│   └── processed/                    # Feature-engineered modeling datasets
│       ├── engineered_features.parquet # 46 features with strict shift(1) zero-leakage
│       └── features_metadata.json    # Feature categories, scaling, and encodings
│
├── models/                           # Serialized models and deployment artifacts
│   ├── candidate_model.pkl           # Best model selected from cross-validation tuning
│   ├── candidate_model_metadata.json # Hyperparameters, CV scores, and feature list
│   └── final_model/
│       └── final_pipeline.pkl        # Production Ridge pipeline (alpha=200.0, 46 features)
│
├── notebooks/                        # Interactive Jupyter research notebooks
│   ├── 01_Data_Collection.ipynb      # FastF1 automated telemetry extraction
│   ├── 03_Data_Cleaning_Preprocessing.ipynb  # Lineage harmonization & validation
│   ├── 04_Exploratory_Data_Analysis.ipynb    # Statistical hypothesis tests & distributions
│   ├── 05_Feature_Engineering_Selection.ipynb # 46-feature derivation & collinearity audits
│   ├── 06_Machine_Learning_Model_Optimization.ipynb # 8-model CV benchmark & tuning
│   └── 07_Model_Evaluation_Explainability.ipynb    # 2025 test evaluation & SHAP analysis
│
├── reports/                          # Formal engineering documentation & CSV exports
│   ├── model_card.md                 # Production Model Card (Mitchell et al. standard)
│   ├── phase_3_data_quality_report.md
│   ├── phase_4_eda_report.md
│   ├── phase_5_feature_engineering_report.md
│   ├── phase_6_model_report.md
│   ├── phase_7_model_evaluation_report.md
│   ├── phase_9_cleanup_audit_report.md
│   ├── final_test_metrics.csv        # Certified out-of-sample test results
│   ├── final_test_predictions.csv    # Row-level 2025 predictions vs. actuals
│   ├── final_model_coefficients.csv  # Standardized directional feature weights
│   ├── test_permutation_importance.csv # Permutation importance rankings
│   ├── model_comparison.csv          # CV benchmarks across 8 model families
│   ├── hyperparameter_results.csv    # Alpha regularization sweep results
│   ├── cross_validation_folds.json   # 5-fold temporal split specifications
│   └── case_studies.json             # Granular prediction explainability examples
│
├── scripts/                          # Automated execution pipelines & CLI tools
│   ├── predict_upcoming_race.py      # CLI tool for upcoming/custom race predictions
│   ├── run_feature_pipeline.py       # Generates engineered features from interim data
│   ├── run_phase6_models.py          # Executes cross-validation benchmarks & tuning
│   ├── run_phase7_evaluation.py      # Evaluates finalized model on 2025 test set
│   └── build_phase3_notebook.py ...  # Programmatic notebook builders
│
├── src/                              # 2D Race Replay and Telemetry Engine
│   ├── f1_data.py                    # FastF1 telemetry parser & Safety Car simulation
│   ├── run_session.py                # Arcade replay launcher & process coordinator
│   ├── ui_components.py              # Arcade HUD, leaderboard, and interactive buttons
│   ├── bayesian_tyre_model.py        # Bayesian tyre degradation model
│   ├── tyre_degradation_integration.py # Live tyre degradation integration
│   ├── interfaces/                   # Arcade window interfaces (race, qualifying, practice)
│   ├── gui/                          # PySide6 selection dialogs & PitWall windows
│   ├── insights/                     # Custom telemetry analysis tools & charts
│   ├── services/                     # TCP telemetry stream server and client
│   ├── cli/                          # Command-line session selection menus
│   └── lib/                          # Helpers (seasons, sectors, tyre compounds, time)
│
├── tests/                            # 140 passing regression & integration tests
│   ├── test_future_predictor.py      # Tests for upcoming race prediction engine
│   ├── test_app_integration.py       # Streamlit UI page import and integration tests
│   ├── test_temporal_leakage.py      # Validates strict chronological shift(1) isolation
│   ├── test_preprocessing.py         # Missing value imputation & one-hot encoding tests
│   ├── test_feature_engineering.py   # Feature derivation logic tests
│   ├── test_model_training.py        # Pipeline serialization and fit tests
│   ├── test_model_explainability.py  # SHAP and permutation importance tests
│   ├── test_data_validation.py       # Parquet integrity and schema consistency tests
│   ├── test_imports.py               # Dependency verification tests
│   ├── test_main.py                  # CLI argument parser tests
│   ├── test_main_cache.py            # Cache management tests
│   └── data_collection/              # FastF1 collector validation tests
│
├── main.py                           # Replay engine entry point (GUI/CLI/Viewer)
├── MASTER_SPECIFICATION.md           # Engineering blueprint across all phases
├── requirements.txt                  # Production runtime dependencies
├── requirements-dev.txt              # Testing, development & formatting tools
├── pytest.ini                        # Pytest configuration
├── LICENSE                           # MIT License
└── contributors.md                   # Author and maintainer attribution
```

---

## ⚙️ Installation & Environment Setup

### 1. Prerequisites
- **Python:** 3.11, 3.12, 3.13, or 3.14
- Recommended: Dedicated virtual environment

### 2. Clone Repository & Setup Virtual Environment
```bash
# Clone the repository
git clone https://github.com/AryaanTaimur-18/Velocity-Lab.git
cd Velocity-Lab

# Create virtual environment
python -m venv venv

# Activate on Windows:
.\venv\Scripts\activate

# Activate on macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
# Install core runtime dependencies
pip install -r requirements.txt

# Install development & test dependencies (optional, for running tests)
pip install -r requirements-dev.txt
```

---

## 🧪 Running the Test Suite

The repository includes **140 comprehensive unit and integration tests** verifying data integrity, zero temporal leakage, feature derivation, model inference, and Streamlit components:

```bash
# Run all tests
pytest

# Run tests with verbose output
pytest -v

# Run specific test modules
pytest tests/test_future_predictor.py -v
pytest tests/test_temporal_leakage.py -v
pytest tests/test_app_integration.py -v
```

---

## 🛠️ CLI Usage Guide

### Machine Learning & Prediction Pipelines

1. **Predict an Upcoming Race:**
   ```bash
   # Interactive prompt:
   python scripts/predict_upcoming_race.py

   # Single command:
   python scripts/predict_upcoming_race.py --driver VER --team red_bull --grid 1 --event Bahrain --year 2026
   ```

2. **Re-run the Complete Feature Engineering Pipeline:**
   ```bash
   python scripts/run_feature_pipeline.py
   ```

3. **Re-run Cross-Validation Model Training & Tuning:**
   ```bash
   python scripts/run_phase6_models.py
   ```

4. **Re-run 2025 Test Set Evaluation & Generate Reports:**
   ```bash
   python scripts/run_phase7_evaluation.py
   ```

### 2D Race Replay System

1. **Run Default Graphical Selection Menu:**
   ```bash
   python main.py
   ```

2. **Run Interactive Terminal Menu:**
   ```bash
   python main.py --cli
   ```

3. **Direct Session Replays:**
   ```bash
   # Grand Prix Race Replay
   python main.py --viewer --year 2025 --round 12

   # Sprint Race Replay
   python main.py --viewer --year 2025 --round 12 --sprint

   # Qualifying Session Replay
   python main.py --viewer --year 2025 --round 12 --qualifying

   # Practice Session Replay (FP1, FP2, FP3)
   python main.py --viewer --year 2025 --round 12 --fp1

   # Custom Playback Speed (e.g. 2x)
   python main.py --viewer --year 2025 --round 12 --playback-speed 2

   # Force Fresh Telemetry Download (bypassing local cache)
   python main.py --viewer --year 2025 --round 12 --refresh-data
   ```

---

## 📝 License & Disclaimers

### License
This project is open-source software licensed under the [MIT License](./LICENSE).

### Disclaimer
This project is an independent research, analytics, and educational application developed by **Syed Burhan Hussain Shah** and **Aryaan Taimur Saeed**. It is not affiliated with, endorsed by, or sponsored by Formula 1, the FIA, Formula One Licensing B.V., Formula One Management, or any related entity. Formula 1, F1, FORMULA ONE, GRAND PRIX, and related marks are registered trademarks of Formula One Licensing B.V. All race telemetry and timing data is sourced from publicly accessible FastF1 APIs for non-commercial educational purposes.

---

Built with ❤️ by **Syed Burhan Hussain Shah** (25-2518) & **Aryaan Taimur Saeed** (25k-2540), Data Science Undergrads
