# Phase 4: Comprehensive Exploratory Data Analysis (EDA) Report
**Project:** F1 Racing Analytics & Prediction System  
**Role:** Syed Burhan Hussain Shah (25-2518) & Aryaan Taimur Saeed (25k-2540), Data Science Undergrads  
**Date:** November 2026  
**Scope:** 2018–2025 Seasons (171 Grand Prix Events, 3,418 Driver Entries)  
**Status:** Completed & Certified  

---

## 1. Executive Summary

This report delivers the comprehensive empirical findings of the **Exploratory Data Analysis (Phase 4)** for the F1 Racing Analytics & Prediction System. The primary modeling objective is to predict a Formula 1 driver's official Grand Prix finishing position (`FinalPosition`, 1.0 to 20.0) as a supervised regression task using strictly pre-race inputs.

The exploratory investigation was executed across our chronologically partitioned datasets:
- **Training Partition (2018–2023):** 2,460 total records across 123 events (2,455 valid target observations used for statistical modeling).
- **Validation Partition (2024):** 479 total records across 24 events.
- **Testing Partition (2025):** 479 records across 24 events (strictly untouched for evaluation).

### Key Takeaways:
1. **The Starting Grid Dominates but Does Not Dictate:** Starting grid position (`GridPosition`) and qualifying position (`QualifyingPosition`) exhibit high rank-order correlation with finishing position ($\rho_s = 0.594$ and $\rho_s = 0.613$, $p < 10^{-230}$). Pole position converts to victory in **55.3%** of races and a podium finish in **82.9%** of races.
2. **Machinery Accounts for the Baseline:** Constructor identity explains the vast majority of performance variance (Kruskal-Wallis $H = 873.54, p = 3.11 \times 10^{-182}$). Top teams (Mercedes, Red Bull, Ferrari) capture over 95% of Grand Prix wins in the training period.
3. **Circuit Geometry Shapes Outcome Volatility:** High-correlation processional circuits (Monaco $r_s = 0.734$, Barcelona $r_s = 0.714$, Shanghai $r_s = 0.758$) contrast sharply with chaotic, high-overtaking, or weather-affected circuits (Hockenheim $r_s = 0.167$, COTA $r_s = 0.373$, Interlagos $r_s = 0.408$).
4. **Midfield & Rear Grid Bear Disproportionate Attrition Risk:** DNF probability depends significantly on grid starting position ($\chi^2 = 15.40, p = 0.00045$). Cars starting in P1–P6 experience an 11.8% DNF rate, compared to 16.7% for P7–P14 and 19.1% for P15–P20.
5. **Regulation Era Shift (2022 Ground-Effect):** While the 2022 regulation overhaul shifted dominance from Mercedes to Red Bull Racing, absolute race-day position volatility ($|\text{PositionDelta}|$) showed no statistically significant change (Mann-Whitney $U = 668,362.5, p = 0.164$).

---

## 2. Dataset Architecture & Structural Analysis

The master cleaned dataset contains **3,418 driver entries** across **171 Grand Prix events** spanning 8 seasons.

### 2.1 Season Composition & Calendar Progression

| Season | Calendar Rounds | Driver Records | Unique Drivers | Official DNFs | DNF Rate (%) | Sprint Format Rounds |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2018** | 21 | 420 | 20 | 85 | 20.2% | 0 |
| **2019** | 21 | 420 | 20 | 66 | 15.7% | 0 |
| **2020** | 15 | 300 | 23 | 55 | 16.2% | 0 |
| **2021** | 22 | 440 | 21 | 68 | 15.5% | 3 |
| **2022** | 22 | 440 | 22 | 77 | 17.5% | 3 |
| **2023** | 22 | 440 | 22 | 68 | 15.5% | 6 |
| **2024** | 24 | 479 | 24 | 60 | 12.5% | 6 |
| **2025** | 24 | 479 | 22 | 62 | 12.9% | 6 |
| **Total** | **171** | **3,418** | **41** | **541** | **15.8%** | **24** |

*Structural Observations:*
- **Attrition Trajectory:** Reliability improvements are steady; DNF rates dropped from ~20.2% in 2018 to ~12.5% in 2024.
- **Sprint Introduction:** Introduced in 2021 (3 rounds), sprints stabilized at 6 rounds per season in 2023–2025, providing valuable pre-race performance information on sprint weekends.

---

## 3. Univariate Statistical Properties

We analyzed the distributional properties of core numerical variables in the training partition (2018–2023, $N = 2,455$ valid targets).

| Variable | Count | Mean | Std Dev | Median | IQR | Min | Max | Skewness | Kurtosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GridPosition`** | 2,455 | 10.490 | 5.760 | 10.0 | 10.0 | 1.0 | 20.0 | +0.001 | -1.205 |
| **`QualifyingPosition`** | 2,455 | 10.485 | 5.759 | 10.0 | 10.0 | 1.0 | 20.0 | +0.001 | -1.205 |
| **`FinalPosition` (Target)** | 2,455 | 10.481 | 5.757 | 10.0 | 10.0 | 1.0 | 20.0 | +0.001 | -1.205 |
| **`Q_DeltaToPole` (s)** | 2,455 | 1.542 | 1.104 | 1.341 | 1.398 | 0.0 | 4.950 | +1.182 | +0.763 |
| **`PositionChange`** | 2,455 | -0.009 | 4.116 | 0.0 | 4.0 | -19.0 | +17.0 | -0.042 | +1.891 |

*Distributional Implications:*
- `GridPosition` and `FinalPosition` display uniform-like characteristics (skewness $\approx 0.0$, negative kurtosis $\approx -1.20$).
- `PositionChange` ($\text{Grid} - \text{Finish}$) is zero-centered and approximately normally distributed with slight leptokurtosis (+1.89), showing that extreme comebacks ($\ge +10$) or heavy drops ($\le -10$) occupy the tails.

---

## 4. Target Variable Analysis (`FinalPosition`)

- **Domain Range:** $1.0 \le \text{FinalPosition} \le 20.0$.
- **Class Balance:** Across 123 training races, exactly 123 drivers finished in P1 through P19, and 118 in P20 (5 races had only 19 classified runners). No single finishing rank is overrepresented.
- **Regression Implications:**
  - Standard Mean Squared Error (MSE) penalizes large positional errors heavily, making models cautious with front-runner drops.
  - Mean Absolute Error (MAE) and Spearman rank-order correlation should serve as the primary metrics for model evaluation.

---

## 5. Qualifying vs. Grid vs. Finishing Position Dynamics

In Formula 1, `QualifyingPosition` measures pure single-lap speed, while `GridPosition` reflects actual starting placement after penalties.

| Predictor | Pearson $r$ with `FinalPosition` | Spearman $\rho_s$ with `FinalPosition` | $p$-value |
| :--- | :---: | :---: | :---: |
| **`QualifyingPosition`** | **0.6124** | **0.6126** | $7.15 \times 10^{-253}$ |
| **`GridPosition`** | **0.5936** | **0.5939** | $5.95 \times 10^{-234}$ |
| **`Q_DeltaToPole`** | **0.3313** | **0.5577** | $9.63 \times 10^{-201}$ |

*Key Findings:*
1. `QualifyingPosition` has a slightly higher correlation with `FinalPosition` than `GridPosition` (0.613 vs. 0.594). When a front-running car receives a grid penalty (e.g., engine change starting P15), the car's underlying pace frequently allows it to recover through the field.
2. Collinearity between `GridPosition` and `QualifyingPosition` is high ($r = 0.945$). Tree-based algorithms (Gradient Boosting, Random Forest) will naturally handle this feature co-occurrence.

---

## 6. Grid Starting Advantage and Conversion Probabilities

Empirical finish probabilities by starting grid position in the training dataset ($N = 2,455$):

| Starting Grid | Starts | Average Finish | Win Rate (%) | Podium Rate (%) | Top 10 (Points) Rate (%) | Avg Positions Gained |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **P1 (Pole)** | 123 | **2.80** | **55.28%** | **82.93%** | **94.31%** | -1.80 |
| **P2** | 123 | **3.85** | **17.89%** | **60.98%** | **93.50%** | -1.85 |
| **P3** | 123 | **4.98** | **12.20%** | **45.53%** | **91.87%** | -1.98 |
| **P4** | 123 | **5.96** | **4.88%** | **37.40%** | **86.18%** | -1.96 |
| **P5** | 123 | **7.11** | **3.25%** | **22.76%** | **83.74%** | -2.11 |
| **P6** | 123 | **7.84** | **2.44%** | **16.26%** | **78.05%** | -1.84 |
| **P7** | 123 | **8.89** | **0.00%** | **9.76%** | **73.17%** | -1.89 |
| **P8** | 123 | **9.63** | **1.63%** | **8.13%** | **68.29%** | -1.63 |
| **P9** | 123 | **10.59** | **0.00%** | **4.07%** | **58.54%** | -1.59 |
| **P10** | 123 | **11.13** | **0.81%** | **4.88%** | **52.03%** | -1.13 |
| **P11–P15** | 615 | **12.92** | **0.16%** | **1.14%** | **30.24%** | +0.08 |
| **P16–P20** | 615 | **15.11** | **0.00%** | **0.16%** | **11.38%** | +2.89 |

*Core Insights:*
- Over **85% of all race victories** (105 of 123) originated from the top 3 grid spots.
- Front-runners exhibit negative average position changes (net loss) due to retirements or being passed, while rear-runners exhibit positive average position changes (net gain) due to retirements ahead.

---

## 7. Driver Performance Profiles

Analysis of drivers with at least 40 Grand Prix starts in the 2018–2023 training data ($N = 12$ drivers):

| Driver | Code | Starts | Mean Finish | Median Finish | Std Dev | Wins | Podiums | Top 10 (%) | Mean Grid | DNF (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lewis Hamilton** | HAM | 123 | **3.87** | 2.0 | 4.17 | 41 | 79 | **93.5%** | 3.89 | 4.9% |
| **Max Verstappen** | VER | 123 | **4.31** | 2.0 | 5.51 | 50 | 86 | **87.8%** | 4.09 | 12.2% |
| **Sergio Perez** | PER | 121 | **7.88** | 6.0 | 5.40 | 5 | 27 | **73.6%** | 8.98 | 10.7% |
| **Charles Leclerc** | LEC | 122 | **7.90** | 6.0 | 5.97 | 5 | 30 | **74.6%** | 6.67 | 17.2% |
| **Valtteri Bottas** | BOT | 123 | **8.19** | 6.0 | 6.14 | 7 | 44 | **63.4%** | 7.15 | 14.6% |
| **Carlos Sainz** | SAI | 122 | **8.44** | 7.0 | 5.23 | 2 | 18 | **73.8%** | 7.76 | 13.9% |
| **Lando Norris** | NOR | 102 | **8.70** | 8.0 | 4.85 | 0 | 13 | **73.5%** | 8.09 | 10.8% |
| **Sebastian Vettel** | VET | 99 | **8.89** | 9.0 | 5.72 | 6 | 23 | **60.6%** | 8.75 | 14.1% |
| **Fernando Alonso** | ALO | 87 | **9.99** | 8.0 | 5.34 | 0 | 9 | **65.5%** | 9.90 | 20.7% |
| **Daniel Ricciardo**| RIC | 108 | **10.33** | 10.5 | 5.30 | 3 | 5 | **50.0%** | 9.87 | 17.6% |
| **Pierre Gasly** | GAS | 121 | **10.74** | 10.0 | 5.03 | 1 | 4 | **53.7%** | 10.36 | 16.5% |
| **Esteban Ocon** | OCO | 102 | **10.75** | 9.0 | 5.18 | 1 | 3 | **54.9%** | 10.79 | 17.6% |

---

## 8. Constructor Performance Hierarchies

Constructor performance in the training dataset ($N = 2,455$):

| Canonical Constructor Lineage | Starts | Mean Finish | Median Finish | Wins | Podiums | Top 10 (%) | Mean Grid | DNF (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mercedes** | 246 | **4.87** | 3.0 | 49 | 133 | **88.2%** | 4.41 | **8.1%** |
| **Red Bull Racing** | 246 | **5.80** | 4.0 | 57 | 115 | **82.1%** | 5.91 | **14.2%** |
| **Ferrari** | 244 | **6.87** | 5.0 | 14 | 80 | **79.9%** | 5.55 | **13.5%** |
| **McLaren** | 246 | **10.08** | 9.0 | 1 | 18 | **57.7%** | 9.96 | **14.6%** |
| **Alpine** | 246 | **10.69** | 9.0 | 1 | 6 | **58.5%** | 10.54 | **19.1%** |
| **Aston Martin** | 246 | **10.92** | 10.0 | 0 | 12 | **51.2%** | 11.85 | **16.7%** |
| **RB** | 245 | **12.50** | 12.0 | 1 | 4 | **33.9%** | 12.91 | **17.6%** |
| **Sauber** | 246 | **13.28** | 13.0 | 0 | 0 | **24.0%** | 14.19 | **15.4%** |
| **Haas F1 Team** | 244 | **14.72** | 16.0 | 0 | 0 | **16.0%** | 13.84 | **20.9%** |
| **Williams** | 246 | **15.09** | 16.0 | 0 | 1 | **9.3%** | 16.13 | **19.5%** |

*Constructor Hierarchy Takeaways:*
- The top 3 teams (Mercedes, Red Bull, Ferrari) capture **97.6% of all wins** (120/123) and **91.9% of all podiums** (328/357).
- Team identity provides an immediate expected-finishing-range ceiling and floor for predictive models.

---

## 9. Circuit Specificity: Processional vs. Volatile Venues

We analyzed the rank-order correlation between grid and finish positions across circuits with at least 40 starts (2+ races):

### 9.1 Top Processional Circuits (High Grid Stickiness / Low Overtaking)
1. **Portuguese GP (Portimão):** $\rho_s = 0.827$, DNF Rate = 5.0%, Mean $|$Delta$|$ = 2.55 positions.
2. **Chinese GP (Shanghai):** $\rho_s = 0.758$, DNF Rate = 10.0%, Mean $|$Delta$|$ = 2.75 positions.
3. **Monaco GP (Monte Carlo):** $\rho_s = 0.734$, DNF Rate = 11.0%, Mean $|$Delta$|$ = 2.76 positions.
4. **Spanish GP (Barcelona):** $\rho_s = 0.714$, DNF Rate = 10.0%, Mean $|$Delta$|$ = 2.85 positions.
5. **French GP (Paul Ricard):** $\rho_s = 0.712$, DNF Rate = 12.5%, Mean $|$Delta$|$ = 3.00 positions.

### 9.2 Top Volatile Circuits (Low Grid Stickiness / High Overtaking & Attrition)
1. **German GP (Hockenheim):** $\rho_s = 0.167$, DNF Rate = **30.0%**, Mean $|$Delta$|$ = **5.85** positions.
2. **United States GP (COTA):** $\rho_s = 0.373$, DNF Rate = 21.0%, Mean $|$Delta$|$ = 4.40 positions.
3. **Brazilian GP (Interlagos):** $\rho_s = 0.408$, DNF Rate = 15.0%, Mean $|$Delta$|$ = 4.60 positions.
4. **Emilia Romagna GP (Imola):** $\rho_s = 0.461$, DNF Rate = 18.3%, Mean $|$Delta$|$ = 4.65 positions.
5. **Australian GP (Albert Park):** $\rho_s = 0.526$, DNF Rate = 23.8%, Mean $|$Delta$|$ = 3.98 positions.

*Modeling Application:* Circuit overtaking indices can be computed as prior features to dynamically scale the weight given to grid position.

---

## 10. Statistical Hypothesis Testing

We conducted five formal statistical hypothesis tests to validate key racing and predictive assumptions.

| ID | Hypothesis Question | Tested Hypotheses | Statistical Test | Test Statistic | $p$-value | Decision | Interpretation |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **H1** | Is starting grid position monotonically associated with finishing position? | $H_0: \rho_s = 0$<br>$H_1: \rho_s > 0$ | Spearman Rank Correlation | $\rho_s = 0.5939$ | $5.95 \times 10^{-234}$ | **Reject $H_0$** | Highly significant positive monotonic association between grid and finish. |
| **H2** | Do finishing position distributions differ across constructor lineages? | $H_0: \text{Medians equal}$<br>$H_1: \text{Medians differ}$ | Kruskal-Wallis $H$-Test | $H = 873.54$ | $3.11 \times 10^{-182}$ | **Reject $H_0$** | Massive, statistically significant constructor performance hierarchy. |
| **H3** | Did the 2022 ground-effect regulation change increase race position volatility ($|\text{PositionDelta}|$)? | $H_0: F_{\text{pre}} = F_{\text{post}}$<br>$H_1: F_{\text{pre}} \ne F_{\text{post}}$ | Mann-Whitney $U$ Test | $U = 668,362.5$ | $0.1636$ | **Fail to Reject $H_0$** | Position volatility shifted from 3.59 to 3.83, but not statistically significant at $\alpha = 0.05$. |
| **H4** | Do net position changes ($\text{Grid} - \text{Finish}$) differ in location across circuits? | $H_0: \text{Circuits equal}$<br>$H_1: \text{Circuits differ}$ | Kruskal-Wallis $H$-Test | $H = 8.39$ | $0.9999$ | **Fail to Reject $H_0$** | In every race, net position gains and losses sum to zero; median remains zero across venues. |
| **H5** | Is DNF occurrence dependent on starting grid tier? | $H_0: \text{Independent}$<br>$H_1: \text{Dependent}$ | $\chi^2$ Test of Independence | $\chi^2 = 15.40$<br>($\text{dof} = 2$) | $0.00045$ | **Reject $H_0$** | DNF hazard is significantly higher in Midfield (16.7%) and Back (19.1%) than Front (11.8%). |

---

## 11. FEATURE ENGINEERING OPPORTUNITIES (Phase 5 Roadmap)

Based on empirical patterns identified, we catalog candidate features for Phase 5. All features strictly comply with the **zero temporal leakage** requirement:

| Feature Concept | Mathematical Definition | Signal & Domain Rationale | Input Variables | Leakage Safeguard |
| :--- | :--- | :--- | :--- | :--- |
| **Driver Rolling Form (EMA)** | $\text{EMA}_k(\text{FinalPosition})_{t-1}$ ($k \in \{3, 5\}$) | Captures driver momentum, confidence, and current setup optimization | Historical `FinalPosition` | Shifted by $+1$ race; strictly calculated on races $< t$ |
| **Constructor Rolling Form (EMA)** | $\text{EMA}_k(\text{TeamAvgFinish})_{t-1}$ ($k \in \{3, 5\}$) | Captures development trajectory, in-season aero upgrades, and reliability | Historical team finishes | Shifted by $+1$ race; strictly calculated on races $< t$ |
| **Teammate Grid Delta** | $\text{GridPosition}_{i,t} - \text{GridPosition}_{\text{teammate},t}$ | Normalizes machinery capability to isolate driver qualifying pace | Current `GridPosition` | Pre-race grid only (within same event $t$) |
| **Teammate Head-to-Head Ratio** | $\frac{\sum_{r=1}^{t-1} \mathbb{I}(\text{Finish}_i < \text{Finish}_{\text{teammate}})}{t-1}$ | Gold standard relative driver capability metric | Historical finishes in season | Strict historical record $< t$ only |
| **Circuit Overtaking Stickiness Index** | $\text{HistoricalMean}(\rho_s(\text{Grid}, \text{Finish}))_{\text{circuit}}$ | Dynamically modulates reliance on grid position based on circuit geometry | Completed seasons' circuit results | Uses only past years' data |
| **Qualifying Pace Ratio** | $\frac{Q\_Best_{i,t}}{\min_{j}(Q\_Best_{j,t})}$ | Continuous, normalized measure of single-lap machinery pace | Current session qualifying times | Available immediately after qualifying |
| **Grid Penalty Indicator** | $\text{GridPosition}_{i,t} - \text{QualifyingPosition}_{i,t}$ | Positive values reveal fast cars starting out of position due to penalties | Pre-race grid & qualy ranks | Both finalized prior to race start |
| **Driver Circuit Experience** | $\sum_{r=1}^{t-1} \mathbb{I}(\text{EventName}_r = \text{EventName}_t)$ | Captures specialized track knowledge and venue history | Prior career starts | Uses only completed events $< t$ |

---

## 12. Dataset Biases, Threats to Validity, and Limitations

1. **Machinery-Driver Confounding:** In Formula 1, machinery accounts for roughly 70–80% of race outcome variance. Without hierarchical or mixed-effects structures, models may over-attribute team performance to driver talent (or vice versa).
2. **Calendar Composition Heterogeneity:** Not all circuits appear in every season (e.g. Mugello, Portimão in 2020 only; Las Vegas added in 2023). Circuit-specific historical sample sizes are unbalanced.
3. **Classification Semantics (DNF vs. Classified):** Drivers completing 90% distance before retiring are classified in the official classification sheet, whereas early crashers receive rear classifications. This creates non-linear residual behavior in bottom ranks.
4. **Collinearity of Pre-Race Predictors:** `GridPosition` and `QualifyingPosition` share a 0.945 correlation. Regularized regression (Ridge, ElasticNet) and tree ensembles are required to prevent coefficient instability.

---

## 13. Deliverables Summary

| Artifact | Path | Status |
| :--- | :--- | :---: |
| **EDA Jupyter Notebook** | [notebooks/04_Exploratory_Data_Analysis.ipynb](file:///e:/OneDrive/Desktop/f1-race-replay-main/notebooks/04_Exploratory_Data_Analysis.ipynb) | **Completed & Fully Executed (45 cells)** |
| **EDA Report** | [reports/phase_4_eda_report.md](file:///e:/OneDrive/Desktop/f1-race-replay-main/reports/phase_4_eda_report.md) | **Completed & Certified** |
| **Implementation Plan** | [IMPLEMENTATION_PLAN.md](file:///e:/OneDrive/Desktop/f1-race-replay-main/IMPLEMENTATION_PLAN.md) | **Updated** |
| **Master Specification** | [MASTER_SPECIFICATION.md](file:///e:/OneDrive/Desktop/f1-race-replay-main/MASTER_SPECIFICATION.md) | **Updated** |

---

## 14. Phase Sign-Off & Transition

**Sign-off:**  
Syed Burhan Hussain Shah (25-2518) & Aryaan Taimur Saeed (25k-2540), Data Science Undergrads  
*Phase 4 Exploratory Data Analysis — APPROVED & CERTIFIED*
