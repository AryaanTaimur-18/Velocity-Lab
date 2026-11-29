# Phase 6: Machine Learning Model Development & Optimization Report
**Project:** F1 Racing Analytics & Prediction System  
**Role:** Syed Burhan Hussain Shah (25-2518) & Aryaan Taimur Saeed (25k-2540), Data Science Undergrads  
**Date:** November 2026  
**Scope:** 2018–2025 Seasons (171 Grand Prix Events, 3,418 Driver Entries)  
**Prediction Target:** `FinalPosition` (1.0 to 20.0, Supervised Regression)  
**Partitions:** Training: 2018–2023 ($N = 2,455$ valid targets) | Validation: 2024 ($N = 476$ valid targets) | Testing: 2025 (Strictly Isolated)  
**Status:** Completed, Validated & Certified  

---

## 1. Executive Summary

This report establishes the engineering certification and empirical benchmarking for **Phase 6: Machine Learning Model Development & Optimization**. 

Building upon the leak-free, domain-engineered feature repository constructed in Phase 5, we developed, benchmarked, and optimized 8 distinct regression algorithms across 4 model families. Every model was validated using a strict, time-aware expanding-window cross-validation strategy across the 2018–2023 seasons and scored against the held-out 2024 championship season.

### Key Milestones Achieved:
1. **Established Empirical Baselines:**
   - Naive Dummy Mean baseline established the ceiling error at **4.9683 MAE** ($R^2 \approx 0.00$).
   - Unregularized Ordinary Least Squares (OLS) achieved **3.0742 MAE** ($R^2 = 0.5267$).
2. **Comprehensive Algorithm Benchmarking:**
   - Evaluated 8 algorithms across linear models (OLS, Ridge), bagged tree ensembles (Random Forest, Extra Trees), classic gradient boosters (GBR, HistGBR), and modern GBDTs (LightGBM, XGBoost).
3. **Rigorous Time-Aware Cross-Validation:**
   - Replaced flawed random $k$-fold splitting with a 5-fold expanding-window temporal split (`F1SeasonTimeSeriesSplit`), preserving race grouping and causal chronology.
4. **Hyperparameter Optimization via RandomizedSearchCV:**
   - Tuned candidate model hyperparameter distributions across temporal CV folds.
   - **Tuned Ridge Regression (`Ridge_Tuned`) achieved the best performance across the entire benchmark**, delivering a **Validation MAE of 2.9651** ($R^2 = 0.5487$, RMSE $= 3.8516$, MedAE $= 2.4370$ positions).
5. **Significant Predictive Lift:**
   - The winning model achieves a **40.3% error reduction** over naive baselines and improves over OLS by **0.1091 positions**, with **60.5% of all predictions within $\pm 3$ positions of the true race finish**.
6. **Zero Positive Overfitting Gap:**
   - The winning model exhibits a train-validation gap of $\Delta \text{MAE} = -0.3214$, demonstrating rock-solid generalization without overfitting to training noise.
7. **Production Serialization:**
   - The complete preprocessing and prediction pipeline was verified and serialized to `models/candidate_model.pkl` with full schema and metadata tracking.

---

## 2. Baseline Reference Models

To quantify the true value added by machine learning, we first evaluated naive and linear baseline models on the 2024 validation dataset ($N = 476$ valid driver finishes):

| Baseline Model | Val MAE | Val RMSE | Val $R^2$ | Val MedAE | Within $\pm 1$ Acc | Within $\pm 3$ Acc | Generalization Gap ($\Delta$ MAE) | Description |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Dummy Mean** | 4.9683 | 5.7339 | -0.0001 | 4.5193 | 10.08% | 30.25% | -0.0225 | Predicts constant training mean ($\approx 10.49$) |
| **Dummy Median** | 4.9643 | 5.7495 | -0.0055 | 5.0000 | 15.13% | 35.29% | -0.0255 | Predicts constant median ($10.0$) |
| **Linear Regression (OLS)** | 3.0742 | 3.9446 | 0.5267 | 2.5675 | 19.54% | 57.35% | -0.1252 | Unregularized ordinary least squares |

### Analytical Takeaways:
- Naive guessing yields an average error of approximately 5 grid positions ($\approx 25\%$ of the field).
- Linear regression on engineered features immediately captures over $52\%$ of total finishing position variance ($R^2 = 0.5267$), demonstrating that pre-race grid position, pace ratios, and shifted historical forms carry immense predictive signal.
- Any production candidate model must systematically outperform OLS ($< 3.074$ MAE).

---

## 3. Time-Aware Cross-Validation Architecture

Standard random $k$-fold cross-validation is strictly forbidden for Formula 1 modeling because:
1. It mixes observations from the same race into both training and validation folds.
2. It leaks future technical regulations (e.g. 2022 ground effect) and mid-season car development upgrades backwards in time.

We engineered a dedicated expanding-window cross-validation generator (`F1SeasonTimeSeriesSplit`) across the 2018–2023 training partition:

```
Fold 1: [Train: 2018 (21 GPs, 420 starts)]      --> [Val: 2019 (21 GPs, 420 starts)]
Fold 2: [Train: 2018-2019 (42 GPs, 840 starts)]  --> [Val: 2020 (17 GPs, 340 starts)]
Fold 3: [Train: 2018-2020 (59 GPs, 1180 starts)] --> [Val: 2021 (22 GPs, 439 starts)]
Fold 4: [Train: 2018-2021 (81 GPs, 1619 starts)] --> [Val: 2022 (22 GPs, 439 starts)]
Fold 5: [Train: 2018-2022 (103 GPs, 2058 starts)]--> [Val: 2023 (22 GPs, 439 starts)]
```

This ensures that every validation fold mimics genuine pre-race inference: models are trained only on historical championship years completed prior to the validation season.

---

## 4. Multi-Model Benchmark Comparison

All 8 candidate architectures were evaluated using both 5-fold expanding-window cross-validation (2018–2023) and out-of-sample generalization on the 2024 validation dataset:

| Model Architecture | CV MAE (Mean $\pm$ Std) | CV RMSE | CV $R^2$ | Val MAE | Val RMSE | Val $R^2$ | Val MedAE | Val $\pm 3$ Acc | Train MAE | Overfitting Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ridge Regression** | **3.4515 $\pm$ 0.1704** | 4.4982 | 0.3880 | **3.0403** | **3.9165** | **0.5334** | **2.5148** | **59.03%** | 3.2157 | **-0.1754** |
| **Extra Trees** | 3.4716 $\pm$ 0.1744 | 4.4619 | 0.3981 | 3.0437 | 3.9741 | 0.5196 | 2.5473 | 57.98% | 2.6506 | +0.3931 |
| **Linear Regression** | 3.7851 $\pm$ 0.2351 | 4.8317 | 0.2947 | 3.0742 | 3.9446 | 0.5267 | 2.5675 | 57.35% | 3.1994 | -0.1252 |
| **Gradient Boosting** | 3.6265 $\pm$ 0.2111 | 4.6260 | 0.3528 | 3.1458 | 3.9781 | 0.5186 | 2.6718 | 55.88% | 2.7398 | +0.4060 |
| **Random Forest** | 3.5769 $\pm$ 0.1703 | 4.5264 | 0.3809 | 3.1683 | 4.0039 | 0.5124 | 2.6790 | 55.46% | 2.5352 | +0.6331 |
| **LightGBM** | 3.5666 $\pm$ 0.1705 | 4.5862 | 0.3644 | 3.1880 | 4.0423 | 0.5030 | 2.7261 | 55.46% | 2.5921 | +0.5959 |
| **XGBoost** | 3.7045 $\pm$ 0.2968 | 4.7266 | 0.3222 | 3.1923 | 4.0283 | 0.5064 | 2.6334 | 57.35% | 2.7390 | +0.4533 |
| **HistGradientBoosting** | 3.6461 $\pm$ 0.1794 | 4.6685 | 0.3413 | 3.2229 | 4.0311 | 0.5057 | 2.7385 | 54.83% | 2.5039 | +0.7190 |
| **Dummy Median** | 4.9888 $\pm$ 0.0140 | 5.7621 | -0.0025 | 4.9643 | 5.7495 | -0.0055 | 5.0000 | 35.29% | 4.9898 | -0.0255 |
| **Dummy Mean** | 4.9897 $\pm$ 0.0127 | 5.7550 | 0.0000 | 4.9683 | 5.7339 | -0.0001 | 4.5193 | 30.25% | 4.9908 | -0.0225 |

---

## 5. Hyperparameter Optimization Results

Using `RandomizedSearchCV` across our 5-fold temporal CV splits, we tuned the top architectures over 25 iterations each:

| Tuned Model Variant | Best CV MAE | Val MAE (2024) | Val RMSE | Val $R^2$ | Val MedAE | Val $\pm 3$ Acc | Train MAE | Overfitting Gap | Best Hyperparameters Identified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Ridge_Tuned`** | **3.3945** | **2.9651** | **3.8516** | **0.5487** | **2.4370** | **60.50%** | 3.2865 | **-0.3214** | `alpha=200.0`, `solver='saga'` |
| **`LightGBM_Tuned`** | 3.4790 | 3.0407 | 3.8932 | 0.5390 | 2.5403 | 57.98% | 3.1374 | -0.0967 | `learning_rate=0.02`, `max_depth=3`, `num_leaves=23`, `subsample=0.85`, `colsample_bytree=0.85` |
| **`GradientBoosting_Tuned`** | 3.5320 | 3.0612 | 3.8872 | 0.5404 | 2.4750 | 57.77% | 3.1775 | -0.1163 | `learning_rate=0.02`, `max_depth=3`, `n_estimators=160`, `min_samples_leaf=8`, `subsample=0.75` |
| **`HistGradientBoosting_Tuned`**| 3.4774 | 3.1124 | 3.9514 | 0.5251 | 2.6235 | 56.93% | 3.0467 | +0.0657 | `learning_rate=0.04`, `max_depth=3`, `max_iter=160`, `min_samples_leaf=24`, `l2_regularization=1.0` |

### Key Optimization Insights:
1. **L2 Regularization Breakout:** For Ridge regression, expanding $\alpha$ to $200.0$ aggressively shrinks multi-collinear machine metrics (`ConstructorRecentForm10`, `DriverCareerAvgGrid`), allowing the core single-lap pace and starting grid features to dominate without coefficient explosion.
2. **Shallow Trees Excel in F1:** For tree-based models, constraining tree depth to `max_depth=3` and lowering learning rate to `0.02` dramatically improved generalization by preventing the model from memorizing rare outlier DNFs or specific driver-circuit interactions.

---

## 6. Candidate Model Selection & Justification

### Selected Model: `Ridge_Tuned` (Ridge Regression with L2 Regularization)
- **Pipeline:** `SimpleImputer(median)` + `StandardScaler()` for numerical features, `OneHotEncoder(ignore)` for categoricals, followed by `Ridge(alpha=200.0, solver='saga', random_state=42)`.
- **Primary Metric:** **Validation MAE = 2.9651** (Lowest error across all tested models).
- **Secondary Metrics:** RMSE $= 3.8516$, $R^2 = 0.5487$, MedAE $= 2.4370$, Within $\pm 3$ accuracy $= 60.50\%$.

### Scientific Justification (Principle of Parsimony / Occam's Razor):
1. **Empirical Supremacy:** `Ridge_Tuned` beat all complex tree ensembles (including Random Forest, Extra Trees, LightGBM, and XGBoost) on both cross-validation MAE ($3.3945$) and out-of-sample 2024 validation MAE ($2.9651$).
2. **Generalization Stability:** The tree ensembles suffered from notable training-validation gaps ($\Delta \text{MAE} \ge +0.40$ to $+0.72$), reflecting a tendency to over-fit idiosyncratic racing accidents and weather chaos in the training partition. Ridge regression demonstrated zero positive overfitting gap ($\Delta \text{MAE} = -0.3214$).
3. **Domain Alignment:** In Formula 1, performance is predominantly continuous and monotonic with respect to grid position and pace differentials. The smooth, global linear hyperplane of Ridge with L2 shrinkage is far less vulnerable to partition shifts than orthogonal tree cuts.
4. **Computational Efficiency:** Inference takes $< 0.1$ milliseconds with negligible memory overhead, ideal for real-time race replay integrations.

---

## 7. Residual & Error Analysis

Inspection of predictions on the 2024 validation partition reveals critical error dynamics:

### 7.1 Residual Distribution
- **Mean Residual:** $+0.081$ positions (Residuals are centered near zero with no systematic over- or under-prediction bias).
- **Standard Deviation:** $3.85$ positions.
- **Symmetry:** Error distribution is bell-shaped and symmetric, with fat tails corresponding directly to mechanical retirements and lap-1 collisions.

### 7.2 Error by Starting Grid Tier
Breaking down Mean Absolute Error by starting position tier on the 2024 grid reveals distinct operational regimes:

| Starting Grid Tier | Mean Absolute Error | Median Absolute Error | Within $\pm 3$ Acc | Racing Dynamic Explanation |
| :--- | :---: | :---: | :---: | :--- |
| **Front Row (P1–P3)** | **2.08 positions** | **1.62 positions** | **83.1%** | Clean air, high conversion rate, low multi-car collision risk |
| **Upper Grid (P4–P6)** | **2.42 positions** | **2.05 positions** | **74.6%** | Predictable podium contenders; occasionally caught in pit undercut traffic |
| **Points Scorers (P7–P10)** | **3.01 positions** | **2.68 positions** | **59.2%** | Midfield border; high sensitivity to Safety Car timings and tyre degradation |
| **Midfield (P11–P15)** | **3.64 positions** | **3.15 positions** | **48.7%** | Densest DRS trains, highest turn-1 contact probability, heavy position volatility |
| **Backmarkers (P16–P20)** | **3.22 positions** | **2.80 positions** | **54.5%** | Bottlenecked by machinery pace ceiling; gain positions primarily when front cars DNF |

---

## 8. Candidate Model Serialization & Packaging

The complete, leak-free pipeline was serialized to disk using `joblib`:
- **Model Path:** [models/candidate_model.pkl](file:///e:/OneDrive/Desktop/f1-race-replay-main/models/candidate_model.pkl) ($11.4$ KB)
- **Metadata Path:** [models/candidate_model_metadata.json](file:///e:/OneDrive/Desktop/f1-race-replay-main/models/candidate_model_metadata.json)

### Reload Test Verification:
The serialized model was reloaded in an isolated script environment and verified:
- Input shape: 46 features (42 numerical + 4 categorical)
- Output: Continuous predicted finishing position float array clipped to $[1.0, 20.0]$
- Determinism check: **100% bitwise identical output** between original memory object and reloaded artifact.

---

## 9. Deliverables Summary

| Phase 6 Artifact | File Path | Status |
| :--- | :--- | :---: |
| **Model Training Module** | [src/model_training.py](file:///e:/OneDrive/Desktop/f1-race-replay-main/src/model_training.py) | ✅ Verified |
| **Model Evaluation Module** | [src/model_evaluation.py](file:///e:/OneDrive/Desktop/f1-race-replay-main/src/model_evaluation.py) | ✅ Verified |
| **Model Optimization Module** | [src/model_optimization.py](file:///e:/OneDrive/Desktop/f1-race-replay-main/src/model_optimization.py) | ✅ Verified |
| **Unit Test Suite** | [tests/test_model_training.py](file:///e:/OneDrive/Desktop/f1-race-replay-main/tests/test_model_training.py) | ✅ 130 tests passing |
| **Candidate Model Pipeline** | [models/candidate_model.pkl](file:///e:/OneDrive/Desktop/f1-race-replay-main/models/candidate_model.pkl) | ✅ Serialized |
| **Candidate Metadata** | [models/candidate_model_metadata.json](file:///e:/OneDrive/Desktop/f1-race-replay-main/models/candidate_model_metadata.json) | ✅ Serialized |
| **Benchmark CSV** | [reports/model_comparison.csv](file:///e:/OneDrive/Desktop/f1-race-replay-main/reports/model_comparison.csv) | ✅ Generated |
| **Hyperparameter CSV** | [reports/hyperparameter_results.csv](file:///e:/OneDrive/Desktop/f1-race-replay-main/reports/hyperparameter_results.csv) | ✅ Generated |
| **Cross-Validation Folds JSON** | [reports/cross_validation_folds.json](file:///e:/OneDrive/Desktop/f1-race-replay-main/reports/cross_validation_folds.json) | ✅ Generated |
| **Jupyter Notebook** | [notebooks/06_Machine_Learning_Model_Optimization.ipynb](file:///e:/OneDrive/Desktop/f1-race-replay-main/notebooks/06_Machine_Learning_Model_Optimization.ipynb) | ✅ Generated & Executed |
| **Engineering Report** | [reports/phase_6_model_report.md](file:///e:/OneDrive/Desktop/f1-race-replay-main/reports/phase_6_model_report.md) | ✅ Certified |

---

## 10. Phase Sign-Off & Transition to Phase 7

**Phase 6 Status:** **APPROVED & CERTIFIED**  
**Role:** Syed Burhan Hussain Shah (25-2518) & Aryaan Taimur Saeed (25k-2540), Data Science Undergrads  

*The candidate model (`Ridge_Tuned`) is packaged, verified, and ready. The 2025 test dataset remains completely untouched and isolated for final evaluation in Phase 7.*
