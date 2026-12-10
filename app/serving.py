"""The served model, loaded once per server process and shared by the pages."""

from __future__ import annotations

import streamlit as st

from src.features.engine import ensure_stockfish
from src.predict import load_served_model


@st.cache_resource(show_spinner="Loading the model (the first visit takes a minute)…")
def served_model():
    """``(name, model)``: the main model if Stockfish can be set up, else the fallback."""
    try:
        ensure_stockfish()
    except Exception as error:  # no network, bad archive...: serve the fallback model
        print(f"Stockfish could not be set up: {error}")
    return load_served_model()
