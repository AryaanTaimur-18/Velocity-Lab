"""
F1 Racing Analytics & Prediction System - Model Explainability Page
Explains feature attribution, directional weights, and individual prediction decompositions.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import plotly.express as px
import streamlit as st

from app.components.charts import DARK_LAYOUT, plot_feature_importance_bar
from app.utils.data_loader import (
    load_case_studies,
    load_explainability_data,
    load_model_card_text,
)
from app.utils.formatting import inject_custom_css

st.set_page_config(
    page_title="Model Explainability — F1", page_icon="🧠", layout="wide"
)
inject_custom_css()

st.title("🧠 Model Explainability & Feature Attribution")
st.markdown("""
Interpret how the **Ridge Production Model** weights pre-race features, single-lap pace metrics, and rolling historical baselines to generate finishing position predictions.
""")

exp_data = load_explainability_data()
df_perm = exp_data["permutation"]
df_coef = exp_data["coefficients"]
case_studies = load_case_studies()

tab1, tab2, tab3 = st.tabs(
    [
        "📊 Global Feature Importance",
        "⚖️ Directional Coefficients",
        "🔍 Prediction Case Studies & Model Card",
    ]
)

# TAB 1: Global Feature Importance
with tab1:
    st.subheader("Permutation Feature Importance (2025 Test Partition)")
    st.markdown(
        "Quantifies the empirical degradation in test MAE when each feature is randomly shuffled across observations:"
    )

    if not df_perm.empty:
        col_fig, col_text = st.columns([3, 2])
        with col_fig:
            fig_perm = plot_feature_importance_bar(df_perm, top_n=10)
            st.plotly_chart(fig_perm, use_container_width=True)

        with col_text:
            st.markdown("""
            ### 🔑 Core Predictive Drivers:
            1. **`DriverCareerAvgFinish` & `Top10Rate`:** Establish the foundational baseline caliber of the competitor.
            2. **`TeammateGridDelta`:** Crucial relative metric. Starting ahead of a teammate in identical equipment provides strong signal of latent machinery speed.
            3. **`ConstructorRecentForm10`:** Captures in-season car development upgrades and team momentum over a 10-race rolling window.
            4. **`GridPosition` & `QualifyingPosition`:** Starting track position slot, establishing the primary geometric constraint on Sunday.
            """)
            st.dataframe(
                df_perm.head(10)[
                    ["Feature", "Importance_Mean", "Importance_Std"]
                ].style.format(
                    {
                        "Importance_Mean": "{:.4f}",
                        "Importance_Std": "{:.4f}",
                    }
                ),
                use_container_width=True,
            )
    else:
        st.warning("Permutation importance data not found.")


# TAB 2: Directional Coefficients
with tab2:
    st.subheader("Standardized Linear Model Weights")
    st.markdown("""
    In our standardized Ridge model, coefficient magnitude indicates sensitivity, while sign indicates directional effect:
    - **Positive Weight (+):** Pushes finishing position backward (worse finish).
    - **Negative Weight (-):** Pulls finishing position forward (better finish / closer to P1).
    """)

    if not df_coef.empty:
        df_top_coef = df_coef.head(15).sort_values(by="Coefficient", ascending=True)

        fig_coef = px.bar(
            df_top_coef,
            y="Transformed_Feature",
            x="Coefficient",
            color="Direction",
            color_discrete_map={
                "Worse Finish (+Pos)": "#e74c3c",
                "Better Finish (-Pos)": "#2ecc71",
            },
            orientation="h",
            title="<b>Top 15 Feature Weights & Directional Impacts</b>",
        )
        fig_coef.add_vline(x=0, line_dash="dash", line_color="#ffffff")
        fig_coef.update_layout(**DARK_LAYOUT, height=500)
        st.plotly_chart(fig_coef, use_container_width=True)

        st.dataframe(
            df_coef.head(20)[
                ["Transformed_Feature", "Coefficient", "Direction"]
            ].style.format(
                {
                    "Coefficient": "{:+.4f}",
                }
            ),
            use_container_width=True,
        )
    else:
        st.warning("Model coefficient data not found.")


# TAB 3: Case Studies & Model Card
with tab3:
    st.subheader("Granular Prediction Case Studies")
    st.markdown(
        "Dissecting individual predictions across accurate, median, and outlier error scenarios on the 2025 grid:"
    )

    if case_studies:
        c1, c2, c3 = st.columns(3)

        with c1:
            best = case_studies.get("Best_Case", {})
            st.success(f"**High Accuracy Case: {best.get('Driver')}**")
            st.markdown(f"""
            - **Event:** {best.get("Event")}
            - **Starting Grid:** P{best.get("Grid", 0):.0f}
            - **Actual Finish:** P{best.get("Actual", 0):.0f} ({best.get("Status")})
            - **Predicted:** P{best.get("Predicted", 0):.2f}
            - **Absolute Error:** **{best.get("Error", 0):.2f} spots**
            
            *Why Accurate:* Normal racing pace with zero incidents; matched expected midfield pace.
            """)

        with c2:
            med = case_studies.get("Median_Case", {})
            st.info(f"**Median Case: {med.get('Driver')}**")
            st.markdown(f"""
            - **Event:** {med.get("Event")}
            - **Starting Grid:** P{med.get("Grid", 0):.0f}
            - **Actual Finish:** P{med.get("Actual", 0):.0f} ({med.get("Status")})
            - **Predicted:** P{med.get("Predicted", 0):.2f}
            - **Absolute Error:** **{med.get("Error", 0):.2f} spots**
            
            *Why Typical:* Russell benefited from tyre wear ahead; small deviation well within expected variance.
            """)

        with c3:
            worst = case_studies.get("Worst_Case", {})
            st.error(f"**Outlier Attrition Case: {worst.get('Driver')}**")
            st.markdown(f"""
            - **Event:** {worst.get("Event")}
            - **Starting Grid:** P{worst.get("Grid", 0):.0f}
            - **Actual Finish:** P{worst.get("Actual", 0):.0f} ({worst.get("Status")})
            - **Predicted:** P{worst.get("Predicted", 0):.2f}
            - **Absolute Error:** **{worst.get("Error", 0):.2f} spots**
            
            *Why High Error:* Exogenous in-race failure or post-race steward ruling (DSQ/DNF).
            """)

    st.divider()
    st.subheader("📄 Official Project Model Card")
    with st.expander(
        "Click to view full Model Card specification (`reports/model_card.md`)"
    ):
        st.markdown(load_model_card_text())
