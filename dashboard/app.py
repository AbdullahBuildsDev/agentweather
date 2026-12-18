"""Streamlit dashboard entry point.

Shows: 24h forecasts for all six metrics, the news-style report, an Agent Activity
panel (alerts), EDA and SHAP/LIME explanations, drift events, and failed agent calls.
"""

import streamlit as st

st.set_page_config(page_title="AgentWeather", layout="wide")
st.title("AgentWeather")
st.caption("24-hour weather & air-quality forecasts")

# TODO: build panels
