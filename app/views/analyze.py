"""Analyze a game: paste a Lichess link or a PGN, get both players' estimated ratings."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from components import curve_chart, game_viewer

from src import config
from src.analysis import Analysis, analyze
from src.lichess import LichessError, pgn_from_input
from src.predict import InvalidGame, engine_evals, load_served_model, stockfish_available
from src.replay import ending

PLAYERS = {0: "White", 1: "Black"}


@st.cache_resource(show_spinner="Loading the model…")
def served_model():
    return load_served_model()


@st.cache_data(max_entries=64, show_spinner=False)
def cached_analysis(pgn: str, model_name: str) -> Analysis:
    _, model = served_model()
    return analyze(pgn, model, model_name, engine_evals)


def headline(result: Analysis) -> str:
    row = result.row
    moves = (row["num_plies"] + 1) // 2
    return (
        f"**{result.names['white']}** vs. **{result.names['black']}** · "
        f"{row['speed'].capitalize()} {row['base_seconds'] // 60}+{row['increment_seconds']} · "
        f"{row['opening'] or 'Unknown opening'} · **{row['result']}**, "
        f"{ending(row['moves_uci'], row['result'], row['termination']).lower()} · {moves} moves"
    )


def estimate_cards(result: Analysis) -> None:
    row = result.row
    for color, player in PLAYERS.items():
        estimate = result.estimates.row(color, named=True)
        actual = row[f"{player.lower()}_elo"]
        delta = f"{estimate['pred'] - actual:+.0f} vs. Lichess rating {actual}" if actual else None
        st.metric(
            f"{player} · {result.names[player.lower()]}",
            f"{estimate['pred']:.0f}",
            delta=delta,
            delta_color="off",
            help="Median estimate. The model's 80% interval is shown below.",
        )
        st.caption(f"80% interval: {estimate['q10']:.0f}–{estimate['q90']:.0f}")


st.title("Analyze a game")
st.caption(
    "Paste a Lichess game link (or its id) or the PGN of a blitz or rapid game. The model "
    "estimates each player's rating from the moves, the clocks and Stockfish evaluations; "
    "the players' names and ratings are never used."
)

with st.form("game"):
    text = st.text_area("Lichess link or PGN", height=110,
                        placeholder="https://lichess.org/abcdEFGH")
    submitted = st.form_submit_button("Analyze", type="primary")
if submitted:
    st.session_state.analyze_input = text

entered = st.session_state.get("analyze_input", "").strip()
if not entered:
    st.stop()

model_name, _ = served_model()
if model_name != config.MAIN_MODEL:
    st.warning("Stockfish is not available here, so the estimates come from the model without "
               "engine inputs, which is less accurate (test error 219 vs. 194 points).")
try:
    pgn = pgn_from_input(entered)
    with st.spinner("Running Stockfish and the model…"):
        result = cached_analysis(pgn, model_name)
except (LichessError, InvalidGame) as error:
    st.error(str(error))
    st.stop()
except ValueError as error:  # e.g. several games pasted
    st.error(f"Could not read the game: {error}")
    st.stop()

st.markdown(headline(result))
board, side = st.columns([3, 2], gap="large")
row = result.row
with board:
    ply = game_viewer(list(row["moves_uci"]), list(row["clocks"]),
                      key=f"analyze_{row['game_id']}", evals=result.evals)
with side:
    estimate_cards(result)

st.subheader("How the estimate changes as the game goes on")
curve = result.curve.to_pandas()
curve["player"] = curve["color"].map(PLAYERS)
actual = {player: row[f"{player.lower()}_elo"] for player in PLAYERS.values()}
st.altair_chart(curve_chart(curve, actual, ply), width="stretch")
st.caption(
    f"The estimate after each half-move, from the {config.MIN_PLIES}th on (the models need at "
    "least that many), with the model's 80% interval. Dashed lines: the players' Lichess "
    "ratings; grey line: the position on the board."
)
with st.expander("Model details"):
    st.markdown(
        f"Model: `{model_name}` (LightGBM + GRU + transformer). "
        f"Stockfish: {'yes' if stockfish_available() else 'no'}, "
        f"{config.ENGINE_NODES:,} nodes per position, as in training."
    )
    st.dataframe(pd.DataFrame(result.estimates.to_dicts()), hide_index=True)
