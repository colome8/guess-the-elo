"""Guess the Elo app. Run from the repository root:

    streamlit run app/streamlit_app.py
"""

import streamlit as st

st.set_page_config(page_title="Guess the Elo", page_icon="♟", layout="wide")

pages = [
    st.Page("views/guess.py", title="Guess the Elo", icon="🎯", url_path="guess", default=True),
    st.Page("views/analyze.py", title="Analyze a game", icon="🔍", url_path="analyze"),
    st.Page("views/user.py", title="Rate a player", icon="👤", url_path="player"),
]
st.navigation(pages).run()
