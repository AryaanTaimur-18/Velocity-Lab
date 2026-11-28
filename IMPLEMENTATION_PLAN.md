# F1 Racing Analytics & Prediction System — Implementation Plan

## Phase Overview

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Project Setup and Planning | ✅ Complete |
| 2 | FastF1 Data Collection | ✅ Complete |
| 3 | Data Cleaning and Preprocessing | ✅ Complete |
| 4 | Exploratory Data Analysis (EDA) | ✅ Complete |
| 5 | Feature Engineering & Selection | ✅ Complete |
| 6 | Model Development | ✅ Complete |
| 7 | Evaluation and Reporting | ✅ Complete |
| 8 | Streamlit Dashboard & Deployment | ✅ Complete |
| 9 | Project Cleanup & Code Quality Audit | ✅ Complete |

## Phase 2: Data Collection — Detailed Plan

### 2.1 Environment Setup
- [x] Install FastF1 (v3.9.2)
- [x] Configure caching in `data/cache/`
- [x] Verify API connectivity

### 2.2 Module Architecture
```
src/data_collection.py          # Main collection pipeline
├── configure_cache()           # Set up FastF1 caching
├── get_season_schedule()       # Retrieve season event list
├── collect_race_results()      # Collect race finishing data
├── collect_qualifying_results()# Collect qualifying session data
├── collect_sprint_results()    # Collect sprint race data
├── collect_event_data()        # Collect single event (all sessions)
├── collect_season_data()       # Collect full season
├── collect_all_seasons()       # Collect 2018-2025
├── validate_event_data()       # Validate collected data
└── run_pipeline()              # Main entry point
```

### 2.3 Data Schema
See MASTER_SPECIFICATION.md for the full raw data schema.

### 2.4 Validation Strategy
1. Test with 3 sample events: 2024 Bahrain, 2024 Monaco, 2025 Australian GP
2. Cross-check against official results
3. Verify DNF handling, grid positions, qualifying times
4. Run full collection only after validation passes

### 2.5 Output Files
- `data/raw/race_results.csv` — All race finishing data (2018–2025)
- `data/raw/qualifying_results.csv` — All qualifying data (2018–2025)
- `data/raw/sprint_results.csv` — Sprint race data (2021–2025)
- `data/raw/events.csv` — Event schedule and metadata

### 2.6 Error Handling
- Retry failed API calls with exponential backoff
- Skip unavailable sessions without crashing
- Log all errors and warnings
- Save progress incrementally (resumable)


## Phase 3: Data Cleaning and Preprocessing — Detailed Record
- [x] Comprehensive raw data audit across 3,418 records (2018–2025, 171 events).
- [x] Missing value classification (structural sprint absences, qualifying eliminations, non-starters).
- [x] Handling of DNS records (Mazepin 2021 Abu Dhabi, Schumacher 2022 Saudi Arabia) via `IsTargetAvailable = False`.
- [x] Handling of 4 unclassified qualifying records via grid imputation and indicator flags.
- [x] Pit-lane start normalization (`StartedFromPitLane = 1`, effective grid 20).
- [x] Canonical constructor lineage mapping (19 historical team names to 10 canonical lineages).
- [x] Outlier investigation: zero genuine racing records removed.
- [x] Implementation of `src/data_validation.py` and `src/preprocessing.py`.
- [x] Scikit-learn `ColumnTransformer` fitted strictly on train split (2018–2023) to eliminate data leakage.
- [x] Chronological partitioning: Train (2018–2023, 2,460 rows), Val (2024, 479 rows), Test (2025, 479 rows, untouched).
- [x] All 19 unit tests passing (`tests/test_data_validation.py`, `tests/test_preprocessing.py`).
- [x] Notebook generated and executed: `notebooks/03_Data_Cleaning_Preprocessing.ipynb`.
- [x] Data quality report generated: `reports/phase_3_data_quality_report.md`.
- [x] Exported data artifacts: `data/interim/cleaned_f1_data.csv`, `data/processed/train.csv`, `data/processed/val.csv`, `data/processed/test.csv`, `data/processed/data_dictionary.csv`.

## Phase 4: Exploratory Data Analysis (EDA) — Detailed Record
- [x] Comprehensive structural audit across 2018–2025 (171 events, 3,418 records).
- [x] Univariate analysis of numerical variables (`GridPosition`, `QualifyingPosition`, `FinalPosition`, `Q_DeltaToPole`, `PositionChange`).
- [x] Dedicated target variable analysis (`FinalPosition` uniform-like distribution, zero-sum bounded [1, 20]).
- [x] Qualifying vs Finishing position dynamics ($\rho_s = 0.613$, $p < 10^{-250}$; position delta distribution).
- [x] Starting grid conversion rates (P1 wins 55.3%, podiums 82.9%; steep decay curve outside P4).
- [x] Driver performance profiling ($N \ge 40$ starts; Hamilton & Verstappen elite metrics, machinery conditioning).
- [x] Constructor performance analysis (Tri-tier hierarchy: Mercedes/Red Bull/Ferrari dominate 97.6% of wins).
- [x] Circuit-specific analysis (Processional tracks like Monaco $r_s = 0.734$ vs volatile tracks like Hockenheim $r_s = 0.167$).
- [x] Temporal trends analysis (Late turbo-hybrid 2018–2021 vs ground-effect 2022–2023).
- [x] Correlation analysis (Pearson linear vs Spearman rank correlation, multicollinearity assessment).
- [x] Statistical hypothesis testing (5 formal tests: H1 grid monotonic association, H2 constructor differences, H3 2022 regulation shift, H4 circuit net position changes, H5 grid tier DNF hazard).
- [x] DNF patterns and race status analysis (Midfield/rear pack bear significantly higher attrition hazard, $\chi^2 = 15.40, p = 0.00045$).
- [x] Non-linear feature relationship investigations.
- [x] Dataset bias and limitation analysis (machinery confounding, calendar shifts, classification semantics).
- [x] Feature Engineering Opportunities catalog compiled for Phase 5 (8 leak-free feature concepts documented).
- [x] Generated and fully executed `notebooks/04_Exploratory_Data_Analysis.ipynb` (45 cells, 1.38 MB).
- [x] Generated comprehensive report `reports/phase_4_eda_report.md`.

## Phase 5: Feature Engineering & Feature Selection — Detailed Record
- [x] Zero temporal data leakage logic established using strict `.shift(1)` chronological calculation.
- [x] Grid & Qualifying derived features engineered (`GridVsQualifying`, `QualifyingPaceRatio`, `FrontRowStart`, `Top5GridStart`, `Top10GridStart`).
- [x] Driver historical performance features engineered (`DriverCareerAvgFinish`, `DriverRecentForm3`, `DriverRecentForm5`, `DriverConsistency5`, `DriverCareerPodiumRate`, `DriverCareerTop10Rate`, `DriverCareerDNFRate`, `DriverCareerAvgGrid`, `DriverCareerRaces`, `DriverIsRookie`).
- [x] Constructor historical performance features engineered at team-race level (`ConstructorCareerAvgFinish`, `ConstructorRecentForm5`, `ConstructorRecentForm10`, `ConstructorConsistency5`, `ConstructorCareerWinRate`, `ConstructorCareerPodiumRate`, `ConstructorCareerTop10Rate`, `ConstructorCareerDNFRate`, `ConstructorCareerAvgGrid`).
- [x] Circuit-specific historical features engineered (`DriverCircuitAvgFinish`, `DriverHasCircuitExperience`, `ConstructorCircuitAvgFinish`).
- [x] Teammate relative features engineered (`TeammateGridDelta` within current starting grid).
- [x] Temporal & calendar context features engineered (`SeasonProgress`, `RacesBeforeEvent`, `SeasonPhase_Early`, `SeasonPhase_Late`, `DriverSeasonsActive`).
- [x] Automated temporal leakage validation tests created and verified (`verify_feature_list_leak_free`, `verify_future_permutation_invariance`, `run_comprehensive_leakage_audit`).
- [x] Statistical feature selection and redundancy analysis completed on training data (Mutual Information, Spearman rank correlation, preliminary Random Forest screening).
- [x] 15 redundant or collinear features formally pruned and documented.
- [x] Master engineered dataset (3,418 rows, 93 cols) and chronological splits exported (`train_features.csv`, `val_features.csv`, `test_features.csv`, `feature_dictionary.csv`).
- [x] 29 unit tests passing cleanly in pytest (`tests/test_feature_engineering.py`, `tests/test_temporal_leakage.py`, `tests/test_data_validation.py`, `tests/test_preprocessing.py`).
- [x] Complete 19-section Jupyter notebook generated and executed: `notebooks/05_Feature_Engineering_Selection.ipynb` (35 cells, 493 KB).
- [x] Comprehensive engineering report generated: `reports/phase_5_feature_engineering_report.md`.

## Phase 6: Machine Learning Model Development & Optimization — Detailed Record
- [x] Implemented time-aware cross-validation generator (`F1SeasonTimeSeriesSplit`) across 2018–2023 training partition (5 expanding-window folds).
- [x] Constructed modular Scikit-learn pipelines with separate ColumnTransformers for linear models (scaling + one-hot) and tree models (median imputation + ordinal encoding).
- [x] Established naive baseline benchmarks: `DummyMean` (MAE 4.9683, $R^2 \approx 0.00$), `DummyMedian` (MAE 4.9643), `LinearRegression` (MAE 3.0742, $R^2 = 0.5267$).
- [x] Benchmarked 8 distinct regression algorithms across 4 model families: Ridge, Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, LightGBM, XGBoost.
- [x] Evaluated all models on the held-out 2024 validation dataset ($N = 476$ valid targets).
- [x] Conducted hyperparameter optimization via `RandomizedSearchCV` within the temporal CV loop for top architectures (`Ridge`, `GradientBoosting`, `HistGradientBoosting`, `LightGBM`).
- [x] Identified winning model: `Ridge_Tuned` with $\alpha = 200.0$ and `saga` solver, achieving **Validation MAE = 2.9651** ($R^2 = 0.5487$, RMSE = 3.8516, MedAE = 2.4370 positions).
- [x] Delivered a **40.3% error reduction** over naive baselines and outperformed unregularized OLS by 0.1091 positions.
- [x] Achieved **60.5% accuracy within $\pm 3$ positions** and demonstrated zero positive overfitting gap ($\Delta \text{MAE} = -0.3214$).
- [x] Serialized winning candidate pipeline to `models/candidate_model.pkl` with JSON metadata tracking.
- [x] Exported benchmark and tuning artifacts: `reports/model_comparison.csv`, `reports/hyperparameter_results.csv`, `reports/cross_validation_folds.json`.
- [x] Generated and fully executed 16-section Jupyter notebook: `notebooks/06_Machine_Learning_Model_Optimization.ipynb` (33 cells, 283 KB).
- [x] Compiled formal certification report: `reports/phase_6_model_report.md`.
- [x] 130 unit tests passing in pytest suite (`tests/test_model_training.py`).
- [x] 2025 test dataset strictly preserved untouched for Phase 7.

## Phase 7: Model Evaluation, Explainability & Interpretation — Detailed Record
- [x] Unblinded and evaluated final test dataset (2025 season, 24 Grand Prix events, 476 valid starts).
- [x] Benchmarked frozen candidate model (trained 2018–2023) and refitted production pipeline (trained 2018–2024).
- [x] Evaluated naive baselines: `DummyMean` (MAE 4.9620), `DummyMedian` (MAE 4.9580), and `GridPosition` (MAE 3.3466, RMSE 4.8066, $R^2 = 0.2949$).
- [x] Refitted production pipeline achieved **3.2866 MAE** (clipped) and **3.2647 MAE** (rounded), delivering a **33.8% error reduction** over naive baselines.
- [x] Improved RMSE by **0.5960 positions** over raw grid baseline ($4.2106$ vs. $4.8066$) and increased explained variance ($R^2$) from $0.2949$ to **$0.4589$** (a **55.6% relative gain**).
- [x] Achieved **64.08% accuracy within $\pm 3$ finishing positions** on unseen 2025 races.
- [x] Decomposed in-race attrition error ("The DNF Tax"): classified finishers average **2.7158 MAE** ($N=419$), while retirements and disqualifications average **7.4830 MAE** ($N=57$).
- [x] Conducted multi-scale explainability via Permutation Feature Importance, standardized coefficients, and Linear SHAP values.
- [x] Extracted granular case studies covering high-accuracy, median racecraft, and outlier retirement scenarios.
- [x] Serialized final production model to `models/final_model/final_pipeline.pkl`.
- [x] Exported granular race predictions (`reports/final_test_predictions.csv`) and evaluation metrics (`reports/final_test_metrics.csv`).
- [x] Generated and fully executed 12-section Jupyter notebook: `notebooks/07_Model_Evaluation_Explainability.ipynb` (27 cells, 310 KB).
- [x] Created comprehensive Model Card (`reports/model_card.md`) and Phase 7 certification report (`reports/phase_7_model_evaluation_report.md`).
- [x] Created `src/model_explainability.py` and `tests/test_model_explainability.py`; all 138 tests passing cleanly in pytest suite.

## Phase 8: Streamlit Dashboard, System Integration, Testing & Deployment — Detailed Record
- [x] Designed and implemented modular Streamlit application architecture (`app/` with pages, components, utils, and assets).
- [x] Configured motorsport-inspired dark theme (`.streamlit/config.toml` and `app/assets/styles.css`).
- [x] Implemented `Home.py` executive landing page with high-level metric cards, scope overview, and 8-phase methodology roadmap.
- [x] Implemented `1_Historical_Analytics.py` with multi-tab interactive Plotly exploration across 2018–2025 (Championship, Drivers, Constructors, Circuits).
- [x] Implemented `2_Race_Predictions.py` pre-race prediction engine consuming `models/final_model/final_pipeline.pkl` with full grid slope visualizer, driver deep-dive inspector, and strict pre-race isolation.
- [x] Implemented `3_Model_Performance.py` presenting certified 2025 test benchmarks, actual vs. predicted diagnostics, residual distributions, and DNF attrition breakdown.
- [x] Implemented `4_Model_Explainability.py` with Permutation Feature Importance, directional linear weights, and prediction case studies.
- [x] Built core application utilities: `app/utils/data_loader.py` (cached loaders), `app/utils/model_loader.py` (singleton model loader), `app/utils/prediction_engine.py` (inference engine), and `app/utils/formatting.py`.
- [x] Built interactive Plotly chart components (`app/components/charts.py`).
- [x] Created comprehensive integration test suite (`tests/test_app_integration.py`); all tests passing.
- [x] Verified headless launch and compilation of all application pages (`streamlit run app/Home.py`).
- [x] Updated `requirements.txt` with full production dependencies.
- [x] Updated `README.md` and `MASTER_SPECIFICATION.md` with complete project documentation.
- [x] Certified all 8 project phases complete and fully operational.

## Phase 9: Project Cleanup, Code Quality & Authenticity Audit — Detailed Record
- [x] Created dedicated `phase-9-project-cleanup` Git branch with baseline commit of all Phases 1–8.
- [x] Recorded baseline test suite: 138 passed, 20 skipped.
- [x] Installed and ran Ruff linter (v0.17.6): identified 596 lint issues across `src/`, `app/`, `tests/`, `scripts/`.
- [x] Applied 387 safe automated fixes (unused imports, import ordering, formatting).
- [x] Applied 35 unsafe-but-correct fixes (`dict()` → `{}` literals, `set([])` → `{}`, unused variable prefixing).
- [x] Manually resolved 3 remaining actionable issues: flattened nested `if` in `leakage_validation.py`, narrowed broad `except Exception` in `2_Race_Predictions.py`, removed dead variables in `run_phase7_evaluation.py`.
- [x] Ran `ruff format` across 73 files (61 reformatted to PEP 8 compliance).
- [x] Remaining 168 ruff warnings are in legacy race-replay GUI code (`src/ui_components.py`, `src/f1_data.py`, `src/bayesian_tyre_model.py`) — intentionally preserved to avoid breaking the original application.
- [x] 6 remaining warnings in `src/data_collection.py` are intentional broad `except Exception` catches around FastF1 API calls that can raise unpredictable network/API errors.
- [x] Updated stale test counts in `README.md` (badge), `reports/model_card.md`, and `IMPLEMENTATION_PLAN.md` from 133 → 138.
- [x] Verified production model artifact integrity: `models/final_model/final_pipeline.pkl` (SHA256: `0b9fca6fcc6f4456...`, 11,770 bytes, 46 features, Ridge α=200.0).
- [x] Final regression test: **138 passed, 20 skipped, 0 failures** — identical to pre-cleanup baseline.
- [x] Generated comprehensive cleanup audit report: `reports/phase_9_cleanup_audit_report.md`.
