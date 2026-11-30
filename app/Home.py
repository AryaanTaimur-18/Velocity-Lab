"""
F1 Racing Analytics & Prediction System - Home Page
Landing page providing project summary, core metrics, and architecture overview.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from app.utils.formatting import inject_custom_css, render_metric_card

# Page configuration
st.set_page_config(
    page_title="F1 Racing Analytics & Prediction System",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

# Header & Branding
st.markdown(
    "<div class='f1-badge'>Formula 1 Data Science & Machine Learning</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='f1-title'>F1 Racing Analytics & Prediction System</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='f1-subtitle'>An independent, peer-grade machine learning platform predicting Grand Prix finishing positions (1–20) using strictly pre-race intelligence.</div>",
    unsafe_allow_html=True,
)

st.divider()

# High-Level Metric Cards (2025 Test Set)
st.subheader("🏁 Certified 2025 Test Set Performance")
col1, col2, col3, col4 = st.columns(4)

with col1:
    render_metric_card(
        label="Final Test MAE",
        value="3.28",
        delta="-33.8% vs Naive Mean",
        help_text="Mean Absolute Error on unseen 2025 championship races (476 valid driver starts).",
    )

with col2:
    render_metric_card(
        label="Root Mean Squared Error",
        value="4.21",
        delta="-0.60 vs Starting Grid",
        help_text="Penalizes large errors; significantly outperforms the starting grid baseline (RMSE 4.81).",
    )

with col3:
    render_metric_card(
        label="Variance Explained (R²)",
        value="0.459",
        delta="+55.6% vs Starting Grid",
        help_text="Explains 45.9% of total finishing position variance in unseen 2025 races.",
    )

with col4:
    render_metric_card(
        label="Accuracy (±3 Positions)",
        value="64.1%",
        delta="Nearly 2 in 3 Predictions",
        help_text="Percentage of predicted positions landing within 3 places of official classification.",
    )

st.markdown("<br>", unsafe_allow_html=True)

# Project Overview & Scope
col_left, col_right = st.columns([3, 2])

with col_left:
    st.subheader("📋 Executive Project Scope")
    st.markdown("""
    - **Prediction Target:** `FinalPosition` ($1.0$ to $20.0$), formulated as a continuous regression problem with optional integer rounding.
    - **Temporal Scope:** 8 Formula 1 Seasons (**2018–2025**), covering **171 Grand Prix events** and **3,418 driver entries**.
    - **Production Algorithm:** **Ridge Regression** with heavy L2 Tikhonov regularization (alpha = 200.0, `solver='saga'`) and dual ColumnTransformer preprocessing.
    - **Zero Data Leakage:** All historical performance features enforce strict `.shift(1)` chronological computation. Future race results, race pace, fastest laps, pit stops, and current-race DNF events are strictly excluded from pre-race inputs.
    """)

    st.info("""
    **💡 The DNF Tax Discovery:**  
    For drivers who successfully complete the Grand Prix ($N = 419$), the system predicts finishing positions with an **MAE of only 2.72 positions**. The remaining error is driven by unpredictable mechanical retirements, crashes, and steward disqualifications ($N = 57$, averaging 7.48 positions of error).
    """)

with col_right:
    st.subheader("🔬 Chronological Partitions")
    partition_data = pd.DataFrame(
        [
            {
                "Partition": "Training (CV)",
                "Seasons": "2018–2023",
                "Starts": "2,455",
                "Role": "Model training & 5-fold temporal CV",
            },
            {
                "Partition": "Validation",
                "Seasons": "2024",
                "Starts": "476",
                "Role": "Hyperparameter tuning & selection",
            },
            {
                "Partition": "Final Test",
                "Seasons": "2025",
                "Starts": "476",
                "Role": "Untouched final generalization test",
            },
        ]
    )
    st.dataframe(partition_data, hide_index=True, use_container_width=True)

    st.subheader("🛠️ Technology Stack")
    st.markdown("""
    - **Core ML:** Scikit-learn 1.9, SciPy, Joblib
    - **Data Pipeline:** FastF1, Pandas 2.3, NumPy 2.4
    - **Explainability:** SHAP 0.54, Permutation Importance
    - **Dashboard UI:** Streamlit 1.60, Plotly 6.9
    """)

st.divider()

# Methodology Pipeline
st.subheader("🔄 End-to-End Data Science Methodology")
steps = [
    (
        "Phase 1 & 2",
        "Data Collection",
        "Retrieved 8 seasons of telemetry, qualifying ranks, and race classifications via FastF1.",
    ),
    (
        "Phase 3",
        "Cleaning & Lineage",
        "Resolved constructor mergers (19 teams → 10 canonical lineages), handled pit starts and DNS records.",
    ),
    (
        "Phase 4",
        "Exploratory Analysis",
        "Hypothesis testing on grid conversion, constructor variance ($H=873.5$), and DNF tier hazards.",
    ),
    (
        "Phase 5",
        "Feature Engineering",
        "Constructed 46 pre-race features: pace ratios, teammate grid deltas, and shift(1) rolling baselines.",
    ),
    (
        "Phase 6",
        "Model Optimization",
        "Benchmarked 8 model families across 5-fold expanding-window CV; tuned Ridge Regression.",
    ),
    (
        "Phase 7",
        "Evaluation & SHAP",
        "Unblinded 2025 test dataset ($N=476$); confirmed 33.8% error reduction over naive guessing.",
    ),
    (
        "Phase 8",
        "System Deployment",
        "Modular Streamlit analytics dashboard integrating the finalized production pipeline.",
    ),
]

cols = st.columns(len(steps))
for i, (phase, title, desc) in enumerate(steps):
    with cols[i]:
        st.markdown(f"**{phase}**")
        st.markdown(f"*{title}*")
        st.caption(desc)

st.divider()
st.caption(
    "F1 Racing Analytics & Prediction System — Developed by Syed Burhan Hussain Shah 25-2518 & Aryaan Taimur Saeed 25k-2540, Data Science Undergrads"
)
