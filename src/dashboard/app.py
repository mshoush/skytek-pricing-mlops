# """Skytek Pricing — multi-page dashboard."""
# from __future__ import annotations

# import streamlit as st
# from _pages import data_explorer, drift, features, models, overview, predict

# st.set_page_config(page_title="Skytek Pricing", page_icon="✈️", layout="wide")

# PAGES = {
#     "📊 Overview":     overview.render,
#     "🔍 Data Explorer": data_explorer.render,
#     "🧪 Features":     features.render,
#     "🤖 Models":       models.render,
#     "💰 Predict":      predict.render,
#     "📈 Drift":        drift.render,
# }

# choice = st.sidebar.radio("Navigate", list(PAGES.keys()))
# st.sidebar.caption("Skytek Pricing MLOps")
# PAGES[choice]()


"""Skytek Pricing — multi-page dashboard."""
from __future__ import annotations

import streamlit as st
from _pages import (
    data_explorer,
    drift,
    features,
    forecast,
    models,
    offer,
    overview,
    predict,
    slide_deck,
    tuning,
)

st.set_page_config(page_title="Skytek Pricing", page_icon="✈️", layout="wide")

PAGES = {
    "🎞️ Slide Deck":      slide_deck.render,
    "📊 Overview":       overview.render,
    "🔍 Data Explorer":  data_explorer.render,
    "🧪 Features":       features.render,
    "🤖 Models":         models.render,
    "💰 Predict":        predict.render,
    "📈 Forecast (T1)":  forecast.render,
    "🤝 Offer (T2)":     offer.render,
    "📉 Drift":          drift.render,
    "⚙️ Tuning":         tuning.render,
}

choice = st.sidebar.radio("Navigate", list(PAGES.keys()))
st.sidebar.caption("Skytek Pricing MLOps")
PAGES[choice]()
