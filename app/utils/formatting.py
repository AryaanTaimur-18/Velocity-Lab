"""
UI formatting and styling utilities for Streamlit dashboard.
"""

from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CSS_PATH = PROJECT_ROOT / "app" / "assets" / "styles.css"


def inject_custom_css():
    """Inject motorsport-inspired dark theme CSS into the Streamlit session."""
    if CSS_PATH.exists():
        with open(CSS_PATH, "r", encoding="utf-8") as f:
            css = f.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_metric_card(label: str, value: str, delta: str = "", help_text: str = ""):
    """Render a styled motorsport metric card."""
    delta_html = f"<div class='f1-metric-delta'>{delta}</div>" if delta else ""
    help_attr = f"title='{help_text}'" if help_text else ""
    html = f"""
    <div class='f1-metric-card' {help_attr}>
        <div class='f1-metric-label'>{label}</div>
        <div class='f1-metric-value'>{value}</div>
        {delta_html}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)
