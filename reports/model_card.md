# Model Card — F1 Finishing Position Predictor
**Project:** F1 Racing Analytics & Prediction System  
**Model Name:** `Ridge_Production_Final`  
**Model Version:** 1.0.0 (Production Release)  
**Model Artifact Path:** `models/final_model/final_pipeline.pkl`  
**Candidate Artifact Path:** `models/candidate_model.pkl`  
**Date:** November 2026  
**License:** MIT License  

---

## 1. Model Overview

### Intended Use
- **Primary Task:** Supervised regression to predict a Formula 1 driver's final Grand Prix classified finishing position (continuous float $1.0$ to $20.0$, with optional integer rounding).
- **Inference Timing:** Strictly pre-race execution. All predictive features are computed after the official starting grid and qualifying sessions conclude, but **before** the formation lap of the Grand Prix begins.
- **Intended Users:** Race strategists, sports analytics researchers, and interactive race replay visualization platforms (F1 Race Replay).
- **Out-of-Scope Use:** In-race live lap-by-lap betting, live crash prediction, or post-race steward penalty appeals.

---

## 2. Model Architecture & Preprocessing Pipeline

```
Raw Pre-Race Input Data (46 Selected Features)
                 │
                 ├── Numerical Features (42) ──> SimpleImputer(median) ──> StandardScaler()
                 │
                 └── Categorical Features (4) ─> SimpleImputer(most_frequent) ─> OneHotEncoder(ignore)
                                                                │
                                                                ▼
                                      Ridge Regression Estimator (alpha=200.0, solver='saga')
                                                                │
                                                                ▼
                                      Continuous Predicted Finishing Position [1.0, 20.0]
```

### Preprocessing Specifications:
- **Numerical Imputation:** Median strategy fitted strictly on historical training data.
- **Categorical Encoding:** One-Hot Encoding with `handle_unknown='ignore'` across 4 stable categorical attributes (`CanonicalTeam`, `TeamId`, `DriverId`, `EventName`).
- **Feature Regularization:** $L_2$ Tikhonov regularization with $\alpha = 200.0$ and `saga` stochastic average gradient descent solver.
- **Post-Processing:** Continuous outputs are clipped to $[1.0, 20.0]$. Rounding to nearest integer is available for practical classification displays.

---

## 3. Training & Evaluation Data

- **Data Source:** FastF1 Python API (FIA official telemetry, qualifying classifications, and race results).
- **Temporal Coverage:** 2018 through 2025 (8 full championship seasons, 171 Grand Prix events, 3,418 total driver entries).
- **Chronological Partitions:**
  - **Training Partition:** 2018–2023 seasons ($N = 2,455$ valid starts).
  - **Validation Partition:** 2024 season ($N = 476$ valid starts, used for model selection and hyperparameter optimization).
  - **Final Test Partition:** 2025 season ($N = 476$ valid starts, held completely untouched until Phase 7).
- **Temporal Leakage Safeguard:** All historical metrics calculated strictly via `.shift(1)` operations. Permutation invariance mathematically verified ($\Delta = 0.0$).

---

## 4. Evaluation Metrics (2025 Final Test Set)

Evaluated across all 24 Grand Prix events of the unseen 2025 championship season ($N = 476$ valid starts):

| Metric | Refitted Production Pipeline | Frozen Phase 6 Candidate | GridPosition Baseline | DummyMean Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **Mean Absolute Error (MAE)** | **3.2866** (3.2647 Rounded) | 3.4161 | 3.3466 | 4.9620 |
| **Root Mean Squared Error (RMSE)**| **4.2106** (4.1983 Rounded) | 4.3039 | 4.8066 | 5.7244 |
| **$R^2$ (Variance Explained)** | **0.4589** (0.4620 Rounded) | 0.4347 | 0.2949 | -0.0001 |
| **Median Absolute Error (MedAE)**| **2.7964** (3.0000 Rounded) | 2.8842 | 2.0000 | 4.5193 |
| **Within $\pm 1$ Position Accuracy** | **16.60%** (26.68% Rounded) | 15.76% | 38.24% | 10.08% |
| **Within $\pm 2$ Positions Accuracy**| **35.71%** (44.54% Rounded) | 35.08% | 52.94% | 20.17% |
| **Within $\pm 3$ Positions Accuracy**| **54.83%** (64.08% Rounded) | 51.68% | 63.87% | 30.25% |

### Stratified Metric Highlights:
- **Finished Races Only ($N = 419$):** **MAE = 2.7158 positions**.
- **Retirements & Disqualifications ($N = 57$):** **MAE = 7.4830 positions**.
- **Front-Row Starters (P1–P3):** **MAE = 2.18 positions** (84.7% within $\pm 3$ places).
- **Midfield Starters (P11–P15):** **MAE = 3.83 positions** (48.7% within $\pm 3$ places).

---

## 5. Model Explainability & Key Drivers

Feature attribution performed via Permutation Importance and Linear SHAP values indicates that predictions are governed by:
1. **Grid Position (`GridPosition`) & Qualifying Rank (`QualifyingPosition`):** Strongest positive drivers of finish ($\beta = +1.84$ and $+1.61$).
2. **Teammate Grid Delta (`TeammateGridDelta`):** Significant performance differentiator ($\beta = +0.42$), confirming that outperforming a teammate in equal equipment signals latent car pace.
3. **Constructor Historical Form (`ConstructorRecentForm10`):** Anchors the baseline tier of machinery.
4. **Driver Long-Term Form (`DriverCareerAvgFinish`, `DriverCareerTop10Rate`):** Modulates consistency and conversion probability.

---

## 6. Known Limitations & Caveats

1. **Inherent Pre-Race Ceiling:** No pre-race model can anticipate in-race mechanical breakdowns, first-lap collisions, weather shifts, Safety Car timing luck, or botched pit stops.
2. **Machinery Dominance:** Car performance accounts for approximately $80\%$ of outcome variance. Sudden aerodynamic upgrades or failures require 2–3 races of shift-1 history before the model fully adapts.
3. **Midfield Density:** The delta between P7 and P15 in qualifying is often $< 0.3$ seconds, making midfield finishing orders highly volatile.

---

## 7. How to Load and Run Inference

```python
import joblib
import pandas as pd
import numpy as np

# Load serialized production pipeline
payload = joblib.load('models/final_model/final_pipeline.pkl')
pipeline = payload['pipeline']

# Prepare pre-race features DataFrame (must include the 46 selected features)
# df_race_prerace = ...
raw_preds = pipeline.predict(df_race_prerace)
clipped_preds = np.clip(raw_preds, 1.0, 20.0)
rounded_preds = np.round(clipped_preds).astype(int)
```

---

## 8. Verification & Governance

- **Pytest Suite:** 138 automated unit tests passing cleanly with zero regressions.
- **Temporal Leakage Audit:** 100% verified leak-free.
- **Model Sign-Off:** Syed Burhan Hussain Shah (25-2518) & Aryaan Taimur Saeed (25k-2540), Data Science Undergrads, November 2026.
