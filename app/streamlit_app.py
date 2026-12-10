"""Guess the Elo app. Run from the repository root:

    streamlit run app/streamlit_app.py
"""

import streamlit as st

st.set_page_config(page_title="Guess the Elo", page_icon="♟", layout="wide")

pages = [
    st.Page("pages/guess.py", title="Guess the Elo", icon="🎯", default=True),
]
st.navigation(pages).run()
