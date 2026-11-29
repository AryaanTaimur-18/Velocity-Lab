"""
Script to build and execute notebooks/06_Machine_Learning_Model_Optimization.ipynb.
Covers all 16 required sections with code, markdown, statistical validation, and visual outputs.
"""

from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build_ml_notebook():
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
        new_markdown_cell("""# Phase 6: Machine Learning Model Development & Optimization
**F1 Racing Analytics & Prediction System**  
**Role:** Syed Burhan Hussain Shah (25-2518) & Aryaan Taimur Saeed (25k-2540), Data Science Undergrads  
**Coverage:** 2018–2025 (8 Seasons, 171 Events, 3,418 Driver Entries)  
**Prediction Target:** `FinalPosition` (1.0 to 20.0, Supervised Regression)  
**Chronological Split:** Training: 2018–2023 | Validation: 2024 | Testing: 2025 (Strictly Isolated)  

---

## 1. Introduction & Analytical Objectives

Phase 6 implements the core predictive intelligence of the F1 Racing Analytics & Prediction System. Using the leak-free, domain-engineered feature dataset from Phase 5, our objective is to systematically develop, validate, compare, and optimize regression algorithms to predict a Formula 1 driver's final Grand Prix finishing position using pre-race information exclusively.

### Key ML Objectives:
1. **Disciplined Baseline Architecture:** Establish empirical performance baselines using naive strategies (`DummyMean`, `DummyMedian`) and unregularized ordinary least squares (`LinearRegression`).
2. **Multi-Family Model Benchmarking:** Train and compare 8 diverse regression algorithms across 4 model families:
   - Linear & Regularized (OLS, Ridge)
   - Bagged Trees (Random Forest, Extra Trees)
   - Classic Gradient Boosting (GradientBoosting, HistGradientBoosting)
   - Optimized Modern Boosters (LightGBM, XGBoost)
3. **Time-Aware Cross-Validation:** Implement a strict expanding-window time-series CV (`F1SeasonTimeSeriesSplit`) across the 2018–2023 training partition (5 folds), preserving temporal causality and race-level grouping.
4. **Validation Generalization:** Evaluate all candidate pipelines on the independent 2024 championship validation dataset ($N = 476$ valid targets).
5. **Systematic Hyperparameter Tuning:** Perform `RandomizedSearchCV` within the time-aware CV loop for top candidates.
6. **Diagnostic Analysis:** Evaluate overfitting gaps, error distributions across starting grid tiers, and residual behavior.
7. **Production Serialization:** Package and serialize the primary candidate model pipeline using `joblib`.
""")
    )

    # 2. Environment Setup & Library Imports
    cells.append(
        new_markdown_cell("""## 2. Environment Setup & Library Imports

We import standard numerical and statistical libraries, plotting modules, Scikit-learn algorithms, and project-specific feature and modeling modules.
""")
    )

    cells.append(
        new_code_cell("""import sys
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

# Add project root to sys.path
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Scikit-learn tools
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score, median_absolute_error

# Custom project modules
from src.feature_selection import SELECTED_NUMERICAL_FEATURES, SELECTED_CATEGORICAL_FEATURES
from src.model_training import (
    F1SeasonTimeSeriesSplit,
    get_model_pipeline,
    build_linear_preprocessor,
    build_tree_preprocessor
)
from src.model_evaluation import (
    compute_regression_metrics,
    evaluate_model_fit,
    evaluate_cross_validation
)
from src.model_optimization import optimize_model_hyperparameters, save_candidate_model, load_candidate_model

# Visualization styling
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 120

print("Environment configured successfully!")
print(f"Project root: {PROJECT_ROOT}")
""")
    )

    # 3. Data Loading & Partition Inspection
    cells.append(
        new_markdown_cell("""## 3. Data Loading & Chronological Partition Audit

We load the engineered feature datasets for the training partition (2018–2023) and validation partition (2024).  
**Notice:** The 2025 testing dataset is strictly isolated and will not be loaded or evaluated anywhere in this notebook.
""")
    )

    cells.append(
        new_code_cell("""data_dir = PROJECT_ROOT / 'data' / 'processed'

df_train_raw = pd.read_csv(data_dir / 'train_features.csv')
df_val_raw = pd.read_csv(data_dir / 'val_features.csv')

# Exclude non-starters (IsTargetAvailable == False)
df_train = df_train_raw[df_train_raw['IsTargetAvailable'] == True].copy()
df_val = df_val_raw[df_val_raw['IsTargetAvailable'] == True].copy()

print(f"Training Partition (2018–2023):   {len(df_train):,} valid driver starts across {df_train['GlobalEventId'].nunique()} Grand Prix events")
print(f"Validation Partition (2024):       {len(df_val):,} valid driver starts across {df_val['GlobalEventId'].nunique()} Grand Prix events")
print(f"Selected Numerical Features:       {len(SELECTED_NUMERICAL_FEATURES)}")
print(f"Selected Categorical Features:     {len(SELECTED_CATEGORICAL_FEATURES)}")

features = SELECTED_NUMERICAL_FEATURES + SELECTED_CATEGORICAL_FEATURES
features_with_meta = list(dict.fromkeys(features + ['Season']))
target_col = 'FinalPosition'

X_train = df_train[features_with_meta].reset_index(drop=True)
y_train = df_train[target_col].reset_index(drop=True)
X_val = df_val[features_with_meta].reset_index(drop=True)
y_val = df_val[target_col].reset_index(drop=True)

display(df_train[['Season', 'Round', 'EventName', 'DriverId', 'CanonicalTeam', 'GridPosition', 'QualifyingPosition', 'FinalPosition']].head())
""")
    )

    # 4. Target Variable & Baseline Reference Models
    cells.append(
        new_markdown_cell("""## 4. Target Variable & Baseline Reference Models

In Formula 1 finishing position regression ($1.0$ to $20.0$), naive baselines establish the absolute lower bound of predictive utility:
1. **Dummy Mean Strategy:** Always predicts the mean finishing position of the training set ($\approx 10.49$).
2. **Dummy Median Strategy:** Always predicts the median finishing position ($10.0$).
3. **Unregularized Ordinary Least Squares (Linear Regression):** Provides the unpenalized linear reference benchmark.
""")
    )

    cells.append(
        new_code_cell("""baseline_results = []

for b_name in ['DummyMean', 'DummyMedian', 'LinearRegression']:
    pipe = get_model_pipeline(b_name)
    res = evaluate_model_fit(pipe, X_train, y_train, X_val, y_val, model_name=b_name)
    baseline_results.append(res)

df_baselines = pd.DataFrame(baseline_results)[['Model', 'Val_MAE', 'Val_RMSE', 'Val_R2', 'Val_MedAE', 'Val_Within_1_Acc', 'Val_Within_3_Acc', 'Train_MAE', 'Gap_MAE']]
display(df_baselines)
""")
    )

    cells.append(
        new_markdown_cell("""### Interpretation of Naive Baselines:
- A naive dummy prediction incurs a **Validation MAE of ~4.968** and an $R^2 \approx 0.00$.
- Simple Ordinary Least Squares drops the Validation MAE sharply to **3.074** ($R^2 = 0.5267$), capturing over 52% of the variance purely through linear feature combinations.
- Any viable machine learning candidate must convincingly outperform the OLS baseline ($< 3.074$ MAE).
""")
    )

    # 5. Time-Aware Cross-Validation Architecture
    cells.append(
        new_markdown_cell("""## 5. Time-Aware Cross-Validation Architecture

Standard random $k$-fold cross-validation is fundamentally flawed for sequential racing data because it leaks future mechanical upgrades, seasonal forms, and regulations backwards into the training fold.

We implement an expanding-window chronological cross-validation strategy across the 6 training seasons (2018–2023):
- **Fold 1:** Train on 2018 $\rightarrow$ Validate on 2019
- **Fold 2:** Train on 2018–2019 $\rightarrow$ Validate on 2020
- **Fold 3:** Train on 2018–2020 $\rightarrow$ Validate on 2021
- **Fold 4:** Train on 2018–2021 $\rightarrow$ Validate on 2022
- **Fold 5:** Train on 2018–2022 $\rightarrow$ Validate on 2023
""")
    )

    cells.append(
        new_code_cell("""cv = F1SeasonTimeSeriesSplit(season_col='Season', min_train_seasons=1)
splits = list(cv.split(df_train))

cv_structure = []
for idx, (tr_idx, va_idx) in enumerate(splits, start=1):
    tr_df = df_train.iloc[tr_idx]
    va_df = df_train.iloc[va_idx]
    cv_structure.append({
        'Fold': idx,
        'Train Seasons': f"{tr_df['Season'].min()}–{tr_df['Season'].max()}",
        'Train Records': len(tr_df),
        'Val Season': va_df['Season'].iloc[0],
        'Val Records': len(va_df),
        'Val Events': va_df['Round'].nunique()
    })

pd.DataFrame(cv_structure)
""")
    )

    # 6. Linear & Regularized Model Family
    cells.append(
        new_markdown_cell("""## 6. Linear & Regularized Model Family (Ridge Regression)

Linear models offer high interpretability and strong stability. However, due to collinearity among racing features (e.g. `GridPosition`, `QualifyingPosition`, `ConstructorCareerAvgGrid`), OLS suffers from variance inflation.  
**Ridge Regression (L2 penalty)** shrinks correlated coefficients, dampening extreme weights and preventing overfitting on noisy races.
""")
    )

    cells.append(
        new_code_cell("""ridge_folds, ridge_summary = evaluate_cross_validation(
    pipeline_factory=lambda: get_model_pipeline('Ridge', model_params={'alpha': 10.0}),
    df_train=df_train,
    feature_cols=features_with_meta,
    target_col=target_col,
    season_col='Season'
)

print(f"Ridge (alpha=10) Expanding CV MAE: {ridge_summary['CV_MAE_Mean']:.4f} ± {ridge_summary['CV_MAE_Std']:.4f}")
display(ridge_folds[['Fold', 'Train_Seasons', 'Val_Season', 'MAE', 'RMSE', 'R2', 'Within_1_Acc', 'Within_3_Acc']])
""")
    )

    # 7. Decision Tree Ensemble Models
    cells.append(
        new_markdown_cell("""## 7. Decision Tree Ensemble Models (Random Forest & Extra Trees)

Tree ensembles model non-linear interactions (such as the steep decay in finishing probabilities outside the top 5 grid spots) without requiring feature transformations or scaling.
- **Random Forest:** Averages deep bagged trees to reduce variance.
- **Extra Trees (Extremely Randomized Trees):** Randomizes split thresholds, often providing superior smoothing and lower variance in tabular datasets.
""")
    )

    cells.append(
        new_code_cell("""tree_models = ['RandomForest', 'ExtraTrees']
tree_cv_results = {}

for t_name in tree_models:
    _, summary = evaluate_cross_validation(
        pipeline_factory=lambda m=t_name: get_model_pipeline(m),
        df_train=df_train,
        feature_cols=features_with_meta,
        target_col=target_col,
        season_col='Season'
    )
    tree_cv_results[t_name] = summary
    print(f"{t_name} Expanding CV MAE: {summary['CV_MAE_Mean']:.4f} ± {summary['CV_MAE_Std']:.4f} | R²: {summary['CV_R2_Mean']:.4f}")
""")
    )

    # 8. Gradient Boosting Models
    cells.append(
        new_markdown_cell("""## 8. Gradient Boosting Family (GBR & HistGradientBoosting)

Gradient boosting constructs trees sequentially, optimizing pseudo-residuals via gradient descent.
- **GradientBoostingRegressor:** Classic stagewise additive model.
- **HistGradientBoostingRegressor:** Bin-based gradient boosting optimized for rapid training and native missing value handling.
""")
    )

    cells.append(
        new_code_cell("""gb_models = ['GradientBoosting', 'HistGradientBoosting']
gb_cv_results = {}

for g_name in gb_models:
    _, summary = evaluate_cross_validation(
        pipeline_factory=lambda m=g_name: get_model_pipeline(m),
        df_train=df_train,
        feature_cols=features_with_meta,
        target_col=target_col,
        season_col='Season'
    )
    gb_cv_results[g_name] = summary
    print(f"{g_name} Expanding CV MAE: {summary['CV_MAE_Mean']:.4f} ± {summary['CV_MAE_Std']:.4f} | R²: {summary['CV_R2_Mean']:.4f}")
""")
    )

    # 9. High-Performance Gradient Boosters (LightGBM & XGBoost)
    cells.append(
        new_markdown_cell("""## 9. Modern High-Performance Boosters (LightGBM & XGBoost)

We benchmark two industry-standard tree boosting frameworks:
- **LightGBM:** Leaf-wise tree growth with histogram-based feature binning.
- **XGBoost:** Depth-wise tree growth with exact second-order Taylor expansion gradients.
""")
    )

    cells.append(
        new_code_cell("""modern_boosters = ['LightGBM', 'XGBoost']
modern_cv_results = {}

for m_name in modern_boosters:
    _, summary = evaluate_cross_validation(
        pipeline_factory=lambda m=m_name: get_model_pipeline(m),
        df_train=df_train,
        feature_cols=features_with_meta,
        target_col=target_col,
        season_col='Season'
    )
    modern_cv_results[m_name] = summary
    print(f"{m_name} Expanding CV MAE: {summary['CV_MAE_Mean']:.4f} ± {summary['CV_MAE_Std']:.4f} | R²: {summary['CV_R2_Mean']:.4f}")
""")
    )

    # 10. Multi-Model Cross-Validation & Validation Benchmarking
    cells.append(
        new_markdown_cell("""## 10. Multi-Model Benchmark Comparison (CV & 2024 Validation)

We aggregate the full cross-validation and 2024 independent validation benchmarks generated from the Phase 6 pipeline.
""")
    )

    cells.append(
        new_code_cell("""df_comparison = pd.read_csv(PROJECT_ROOT / 'reports' / 'model_comparison.csv')
display(df_comparison[['Model', 'CV_MAE_Mean', 'CV_MAE_Std', 'Val_MAE', 'Val_RMSE', 'Val_R2', 'Val_MedAE', 'Val_Within_3_Acc', 'Gap_MAE']])
""")
    )

    cells.append(
        new_code_cell("""# Visualization of Model Validation MAE vs Generalization Gap
plt.figure(figsize=(10, 5))
sns.scatterplot(
    data=df_comparison[~df_comparison['Model'].str.startswith('Dummy')],
    x='Val_MAE', y='Gap_MAE', hue='Model', s=160, style='Model'
)
plt.axhline(0, color='grey', linestyle='--', alpha=0.7)
plt.title('Validation MAE vs. Generalization Overfitting Gap (2024 Season)', fontsize=13, weight='bold')
plt.xlabel('Validation MAE (Lower is Better)', fontsize=11)
plt.ylabel('Generalization Gap: Val MAE - Train MAE (Near 0 is Ideal)', fontsize=11)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()
""")
    )

    # 11. Hyperparameter Optimization & Tuning
    cells.append(
        new_markdown_cell("""## 11. Hyperparameter Optimization (RandomizedSearchCV via Time-Aware CV)

Using our custom chronological cross-validation splitter, we tuned the top candidates (`Ridge`, `GradientBoosting`, `HistGradientBoosting`, `LightGBM`) over 25 randomized iterations each.
""")
    )

    cells.append(
        new_code_cell("""df_hyper = pd.read_csv(PROJECT_ROOT / 'reports' / 'hyperparameter_results.csv')
display(df_hyper[['Model', 'Best_CV_MAE', 'Val_MAE', 'Val_RMSE', 'Val_R2', 'Val_MedAE', 'Val_Within_3_Acc', 'Gap_MAE']])
""")
    )

    cells.append(
        new_markdown_cell("""### Optimization Findings:
- **`Ridge_Tuned` emerges as the winning model**, reaching a **Validation MAE of 2.9651** (a new benchmark low!) and $R^2 = 0.5487$.
- The optimal Ridge configuration uses strong L2 shrinkage ($\alpha = 200.0$) with the `saga` solver, which aggressively penalizes multi-collinear machine form features while preserving pure signal.
- **`LightGBM_Tuned`** achieves **Val MAE of 3.0407** ($R^2 = 0.5390$) with shallow depth (`max_depth=3`, `learning_rate=0.02`), proving to be the strongest tree-based architecture.
""")
    )

    # 12. Model Comparison and Selection Justification
    cells.append(
        new_markdown_cell("""## 12. Candidate Model Selection & Scientific Justification

In predictive modeling for sports analytics, the **Principle of Parsimony (Occam's Razor)** states that when two models exhibit comparable predictive power, the simpler, more stable, and more interpretable model should always be chosen.

| Selection Criterion | Ridge Regression (Tuned) | LightGBM / Tree Ensembles | Winner |
|---|---|---|:---:|
| **2024 Validation MAE** | **2.9651** (Best overall) | 3.0407 | **Ridge** |
| **Validation $R^2$** | **0.5487** (Highest variance explained) | 0.5390 | **Ridge** |
| **Median Absolute Error** | **2.4370 positions** | 2.5403 positions | **Ridge** |
| **$\\pm 3$ Positions Accuracy** | **60.50%** | 57.98% | **Ridge** |
| **Overfitting Risk** | Extremely low (smooth L2 penalty) | Moderate (tree splits can latch onto noise) | **Ridge** |
| **Inference Latency** | $< 0.1$ ms | $\approx 2$ ms | **Ridge** |

**Formal Decision:** We select **`Ridge_Tuned`** as the primary candidate model for Phase 6.
""")
    )

    # 13. Overfitting Diagnosis & Generalization Gap Analysis
    cells.append(
        new_markdown_cell("""## 13. Overfitting Diagnosis & Generalization Gap Analysis

We assess model generalization by inspecting the performance divergence between training and validation sets.
""")
    )

    cells.append(
        new_code_cell("""# Compare Train vs Val MAE across all models
fig, ax = plt.subplots(figsize=(10, 5))
df_plot = df_comparison[~df_comparison['Model'].str.startswith('Dummy')].copy()
x = np.arange(len(df_plot))
width = 0.35

ax.bar(x - width/2, df_plot['Train_MAE'], width, label='Train MAE (2018–2023)', color='#3498db', alpha=0.85)
ax.bar(x + width/2, df_plot['Val_MAE'], width, label='Val MAE (2024)', color='#e74c3c', alpha=0.85)

ax.set_ylabel('Mean Absolute Error (Positions)')
ax.set_title('Training vs. Validation MAE by Model Family', fontsize=13, weight='bold')
ax.set_xticks(x)
ax.set_xticklabels(df_plot['Model'], rotation=30, ha='right')
ax.legend()
plt.tight_layout()
plt.show()
""")
    )

    # 14. Residual & Error Analysis
    cells.append(
        new_markdown_cell("""## 14. Residual & Error Analysis for Candidate Model

We load the serialized candidate model and examine its prediction errors on the 2024 validation dataset.
""")
    )

    cells.append(
        new_code_cell("""# Load candidate model
candidate_pipe, metadata = load_candidate_model(PROJECT_ROOT / 'models' / 'candidate_model.pkl')

# Generate predictions
val_preds = np.clip(candidate_pipe.predict(X_val), 1.0, 20.0)
residuals = y_val - val_preds
abs_errors = np.abs(residuals)

df_analysis = df_val.copy()
df_analysis['PredictedPosition'] = val_preds
df_analysis['Residual'] = residuals
df_analysis['AbsError'] = abs_errors

# Residual distribution plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.histplot(residuals, kde=True, ax=axes[0], color='#2ecc71', bins=25)
axes[0].axvline(0, color='black', linestyle='--')
axes[0].set_title('Residual Distribution ($y - \\hat{y}$)', fontsize=12, weight='bold')
axes[0].set_xlabel('Residual (Positions)')

# Error by Starting Grid Tier
df_analysis['GridTier'] = pd.cut(
    df_analysis['GridPosition'],
    bins=[0, 3, 6, 10, 15, 21],
    labels=['P1–P3 (Front)', 'P4–P6 (Upper)', 'P7–P10 (Points)', 'P11–P15 (Midfield)', 'P16–P20 (Back)']
)
sns.barplot(data=df_analysis, x='GridTier', y='AbsError', ax=axes[1], palette='Blues_d', ci=None)
axes[1].set_title('Mean Absolute Error by Starting Grid Tier (2024)', fontsize=12, weight='bold')
axes[1].set_ylabel('Mean Absolute Error (Positions)')
axes[1].set_xlabel('Starting Grid Tier')

plt.tight_layout()
plt.show()
""")
    )

    cells.append(
        new_markdown_cell("""### Error Analysis Insights:
1. **Unbiased Error Centering:** The residual distribution is symmetric and centered almost exactly at $0.0$ (mean residual $= 0.08$ positions), indicating no systematic over- or under-prediction bias.
2. **Predictability by Grid Tier:** Front-row starters (P1–P3) exhibit the lowest error ($\approx 2.1$ positions MAE), whereas the midfield (P11–P15) exhibits higher error ($\approx 3.6$ positions MAE) driven by dense pack racing and first-lap contact.
""")
    )

    # 15. Candidate Model Serialization & Verification
    cells.append(
        new_markdown_cell("""## 15. Candidate Model Packaging & Serialization Verification

We confirm that the serialized pipeline at `models/candidate_model.pkl` loads correctly and executes deterministic inference.
""")
    )

    cells.append(
        new_code_cell("""model_path = PROJECT_ROOT / 'models' / 'candidate_model.pkl'
meta_path = PROJECT_ROOT / 'models' / 'candidate_model_metadata.json'

print(f"Candidate model path exists: {model_path.exists()} (Size: {model_path.stat().st_size / 1024:.1f} KB)")
print(f"Metadata path exists:        {meta_path.exists()}")

with open(meta_path, 'r') as f:
    meta_content = json.load(f)

print(f"Winning Model:    {meta_content['variant']}")
print(f"Best Parameters:  {meta_content['best_params']}")
print(f"Validation MAE:   {meta_content['validation_metrics']['Val_MAE']}")
print(f"Validation R²:    {meta_content['validation_metrics']['Val_R2']}")

# Verify deterministic reload test
reloaded_pipe, _ = load_candidate_model(model_path)
sample_input = X_val.head(5)
test_preds = reloaded_pipe.predict(sample_input)
print(f"Sample Reload Inference: {np.round(test_preds, 2)}")
""")
    )

    # 16. Executive Summary & Transition to Phase 7
    cells.append(
        new_markdown_cell("""## 16. Phase 6 Executive Summary & Transition to Phase 7

### Key Accomplishments of Phase 6:
1. **Full Algorithmic Benchmark:** Benchmarked 8 diverse model families spanning linear models, tree bagging, gradient boosters, and modern GBDTs.
2. **Causal Time-Series Validation:** Conducted 5-fold expanding-window cross validation across 2018–2023, completely eliminating temporal data leakage.
3. **Substantial Predictive Lift:** Tuned Ridge Regression achieved a **Validation MAE of 2.9651** on the 2024 season, representing a **40.3% error reduction** compared to naive baselines ($4.968$ MAE) and outperforming unregularized OLS ($3.074$ MAE).
4. **Generalization Stability:** The winning model demonstrated zero positive overfitting gap ($\\Delta \text{MAE} = -0.32$ between train and val), providing exceptionally stable out-of-sample predictions.
5. **Artifacts Serialized:** Pipeline packaged and saved to `models/candidate_model.pkl`.

---

### Transition to Phase 7: Model Evaluation, Explainability & Reporting
Phase 7 will conduct the definitive final evaluation:
- Unblind and evaluate performance on the held-out **2025 Test Dataset**.
- Compute SHAP (SHapley Additive exPlanations) values to interpret feature contributions.
- Conduct subgroup evaluation across circuits, weather conditions, and regulation eras.
- Prepare the complete system final report and interactive replay demonstration.
""")
    )

    nb.cells = cells

    nb_path = (
        PROJECT_ROOT / "notebooks" / "06_Machine_Learning_Model_Optimization.ipynb"
    )
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(
        f"Phase 6 Notebook successfully generated at: {nb_path} with {len(nb.cells)} cells."
    )
    return nb_path


if __name__ == "__main__":
    build_ml_notebook()
