"""Guess the Elo app. Run from the repository root:

    streamlit run app/streamlit_app.py
"""

import os
import sys
from pathlib import Path

import streamlit as st

# Hosts that only run this script (Streamlit Community Cloud) do not install the project:
# make ``import src`` work from the repository root.
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def export_secrets() -> None:
    """Streamlit Community Cloud keeps settings in st.secrets; the code reads the environment
    (MODELS_REPO, ANSWERS_REPO, HF_TOKEN). Runs before any page imports src.config."""
    try:
        secrets = dict(st.secrets)
    except Exception:  # no secrets file: local run
        return
    for key, value in secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key, value)


export_secrets()

st.set_page_config(page_title="Guess the Elo", page_icon="♟", layout="wide")

from components import mobile_styles  # noqa: E402  (after set_page_config)

mobile_styles()

pages = [
    st.Page("views/guess.py", title="Guess the Elo", icon="🎯", url_path="guess", default=True),
    st.Page("views/analyze.py", title="Analyze a game", icon="🔍", url_path="analyze"),
    st.Page("views/user.py", title="Rate a player", icon="👤", url_path="player"),
]
st.navigation(pages).run()
