"""A Lichess user: rate their latest blitz and rapid games one by one."""

from __future__ import annotations

import time

import streamlit as st
from components import user_games_chart

from src import config
from src.analysis import UserAnalysis, analyze_user
from src.lichess import LichessError, fetch_user_games_pgn
from src.predict import REJECT_MESSAGES, engine_evals, load_served_model


@st.cache_resource(show_spinner="Loading the model…")
def served_model():
    return load_served_model()


CACHE_SECONDS = 600
CACHE_ENTRIES = 32


@st.cache_resource
def results_cache() -> dict:
    """(username, games, model) -> (time, UserAnalysis), shared by all sessions.

    Not ``st.cache_data``: that one replays the elements a function draws, and the progress
    bar lives outside the function.
    """
    return {}


def user_analysis(username: str, max_games: int, model_name: str, progress) -> UserAnalysis:
    cache = results_cache()
    key = (username.lower(), max_games, model_name)
    hit = cache.get(key)
    if hit and time.time() - hit[0] < CACHE_SECONDS:
        return hit[1]
    pgn = fetch_user_games_pgn(username, max_games)
    _, model = served_model()
    result = analyze_user(pgn, username, model, engine_evals, progress)
    cache[key] = (time.time(), result)
    while len(cache) > CACHE_ENTRIES:
        cache.pop(min(cache, key=lambda k: cache[k][0]))
    return result


st.title("Rate a Lichess player")
st.caption(
    "The model rates a player's latest rated blitz and rapid games one at a time, from that "
    "single game, and compares each estimate with the player's Lichess rating at the time."
)
with st.form("user"):
    columns = st.columns([3, 2])
    username = columns[0].text_input("Lichess username", placeholder="username")
    max_games = columns[1].slider("Latest games", 1, config.USER_GAMES_MAX,
                                  config.USER_GAMES_DEFAULT)
    submitted = st.form_submit_button("Rate", type="primary")
if submitted:
    st.session_state.user_query = (username.strip(), max_games)
query = st.session_state.get("user_query")
if not query or not query[0]:
    st.stop()

model_name, _ = served_model()
if model_name != config.MAIN_MODEL:
    st.warning("Stockfish is not available here, so the estimates come from the model without "
               "engine inputs, which is less accurate (test error 219 vs. 194 points).")
status = st.empty()


def show_progress(done: int, total: int) -> None:
    status.progress(done / total, text=f"Running Stockfish on each game… {done}/{total}")


try:
    with st.spinner("Downloading the games from Lichess…"):
        result = user_analysis(query[0], query[1], model_name, show_progress)
except LichessError as error:
    st.error(str(error))
    st.stop()
finally:
    status.empty()

if result.rejected:
    skipped = ", ".join(f"{n} × {REJECT_MESSAGES[reason].split('(')[0].rstrip(' .')}"
                        for reason, n in result.rejected.items())
    st.caption(f"Skipped games: {skipped}.")
if result.games.is_empty():
    st.info("No rated blitz or rapid game that the model can rate was found.")
    st.stop()

actual = result.games["actual"]
if (actual >= config.RATING_MAX).any() or (actual < config.RATING_MIN).any():
    st.warning(
        f"Some of these games were played at a Lichess rating outside "
        f"{config.RATING_MIN}–{config.RATING_MAX}, the range of the training games. The model "
        "has never seen such players and cannot estimate beyond that range, so expect it to "
        "fall short."
    )
summary = result.summary()
columns = st.columns(summary.height)
for column, speed in zip(columns, summary.iter_rows(named=True), strict=True):
    column.metric(
        f"{speed['speed'].capitalize()} · {speed['games']} games",
        f"{speed['estimate']:.0f}",
        delta=f"{speed['estimate'] - speed['actual']:+.0f} vs. mean Lichess rating "
              f"{speed['actual']:.0f}",
        delta_color="off",
        help="Mean of the per-game estimates. Each game is rated on its own.",
    )
    column.caption(f"Average error per game: {speed['mean_abs_error']:.0f} points")

games = result.games.reverse().with_row_index("number", offset=1).to_pandas()
st.altair_chart(user_games_chart(games), width="stretch")
st.caption(
    "Diamonds: the model's estimate from that game alone, with its 80% interval. Circles: the "
    "player's Lichess rating when the game was played. One game says little; the average over "
    "several games is steadier."
)

table = games.sort_values("number", ascending=False).assign(
    side=lambda df: df["color"].map({0: "White", 1: "Black"}),
    score=lambda df: df["user_result"].map({1.0: "won", 0.0: "lost", 0.5: "draw"}),
    estimate=lambda df: df["pred"].round().astype(int),
    interval=lambda df: [f"{lo:.0f}–{hi:.0f}" for lo, hi in zip(df["q10"], df["q90"],
                                                              strict=True)],
    link=lambda df: config.LICHESS_API_URL + "/" + df["game_id"],
)[["date", "speed", "side", "opponent", "score", "estimate", "interval", "actual", "link"]]
st.dataframe(
    table, hide_index=True, width="stretch",
    column_config={
        "actual": st.column_config.NumberColumn("Lichess rating"),
        "link": st.column_config.LinkColumn("Game", display_text="open"),
    },
)
