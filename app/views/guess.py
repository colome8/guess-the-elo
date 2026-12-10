"""Guess the Elo: rate both players of a game, then compare with the model and the truth."""

from __future__ import annotations

import random
import uuid

import pandas as pd
import streamlit as st
from components import game_viewer, rating_chart

from src.answers import AnswerStore
from src.quiz import COLORS, Scoreboard, load_quiz, make_round
from src.replay import ending

RATING_RANGE = (400, 3000)
DEFAULT_GUESS = 1500
GUESS_STEP = 50


@st.cache_data
def quiz() -> pd.DataFrame:
    return load_quiz().to_pandas()


@st.cache_resource
def answer_store() -> AnswerStore | None:
    try:
        return AnswerStore()
    except Exception as error:  # never let saving answers break the game
        print(f"Answers will not be saved: {error}")
        return None


def start_session(n_games: int) -> None:
    state = st.session_state
    state.session = uuid.uuid4().hex[:12]
    state.order = random.Random().sample(range(n_games), n_games)
    state.position = 0
    state.scoreboard = Scoreboard()
    state.revealed = None


def next_game() -> None:
    state = st.session_state
    state.position = (state.position + 1) % len(state.order)
    state.revealed = None
    state.quiz_ply = 0
    for color in COLORS.values():
        state[f"guess_{color}"] = DEFAULT_GUESS


def describe(game: dict) -> str:
    minutes = game["base_seconds"] / 60
    base = f"{minutes:g}" if minutes >= 1 else f"{game['base_seconds']}s"
    moves = (game["num_plies"] + 1) // 2
    return (
        f"**{game['speed'].capitalize()}** {base}+{game['increment_seconds']} · "
        f"{game['opening']} · **{game['result']}**, "
        f"{ending(game['moves_uci'], game['result'], game['termination']).lower()} · "
        f"{moves} moves"
    )


def scoreboard_row(scoreboard: Scoreboard) -> None:
    played = len(scoreboard.rounds)
    human, model = scoreboard.human_mae(), scoreboard.model_mae()
    columns = st.container(key="scoreboard").columns(4)
    columns[0].metric("Games", played)
    columns[1].metric("Your average error", f"{human:.0f}" if played else "–")
    columns[2].metric("Model's average error", f"{model:.0f}" if played else "–")
    columns[3].metric("Games you beat the model", scoreboard.human_wins() if played else "–")


def reveal(round_, game: dict) -> None:
    rows = pd.DataFrame(
        {
            "player": ["White", "Black"],
            "true": [round_.true[c] for c in COLORS.values()],
            "guess": [round_.guess[c] for c in COLORS.values()],
            "pred": [game[f"{c}_pred"] for c in COLORS.values()],
            "q10": [game[f"{c}_q10"] for c in COLORS.values()],
            "q90": [game[f"{c}_q90"] for c in COLORS.values()],
        }
    )
    human, model = sum(round_.human_errors()), sum(round_.model_errors())
    if human < model:
        st.success(f"You were closer than the model this time ({human / 2:.0f} vs. "
                   f"{model / 2:.0f} points off on average).")
    elif human > model:
        st.info(f"The model was closer this time ({model / 2:.0f} vs. {human / 2:.0f} "
                "points off on average).")
    else:
        st.info("A tie.")
    st.altair_chart(rating_chart(rows), width="stretch", height=200)
    table = pd.DataFrame(
        {
            "Actual": rows["true"].to_numpy(),
            "Your guess": rows["guess"].to_numpy(),
            "Model": rows["pred"].round().astype(int).to_numpy(),
            "80% range": [f"{lo:.0f}–{hi:.0f}" for lo, hi in zip(rows["q10"], rows["q90"],
                                                                strict=True)],
        },
        index=pd.Index(rows["player"], name=None),
    )
    st.dataframe(table, width="stretch")
    st.button("Next game", type="primary", on_click=next_game)


st.title("Guess the Elo")
st.caption(
    "Rate both players of a Lichess game, then see how close you and the model came. "
    "The games come from the test set: the model never saw these players while training. "
    "Its estimates use the moves, the clocks and Stockfish evaluations."
)

games = quiz()
if "order" not in st.session_state:
    start_session(len(games))
state = st.session_state
game = games.iloc[state.order[state.position]].to_dict()

scoreboard_row(state.scoreboard)
st.markdown(describe(game))
board, side = st.columns([5, 4], gap="large")
with board:
    game_viewer(list(game["moves_uci"]), list(game["clocks"]), key="quiz",
                evals=list(game["engine_cp"]))
with side:
    if state.revealed is None:
        with st.form("guess"):
            st.markdown("How strong are the players? (Lichess rating)")
            guesses = {}
            for color in COLORS.values():
                state.setdefault(f"guess_{color}", DEFAULT_GUESS)
                # A number box with -/+ is easier than a slider on a phone, and can be typed.
                guesses[color] = st.number_input(color.capitalize(), *RATING_RANGE,
                                                 step=GUESS_STEP, key=f"guess_{color}")
            if st.form_submit_button("Reveal", type="primary"):
                round_ = make_round(game, guesses["white"], guesses["black"])
                state.scoreboard.add(round_)
                state.revealed = round_
                store = answer_store()
                if store is not None:
                    store.save({**round_.record(), "model_name": game["model"],
                                "round": len(state.scoreboard.rounds)}, session=state.session)
                st.rerun()
    else:
        reveal(state.revealed, game)

st.caption(
    f"{len(games)} games drawn evenly from 600 to 2800 rating. Your answers are saved without "
    "any personal data (a random session id and the numbers) to compare humans with the model."
)
