"""Streamlit pieces shared by the pages: the board viewer and the rating comparison chart."""

from __future__ import annotations

from collections.abc import Sequence

import altair as alt
import pandas as pd
import streamlit as st

from src.replay import board_svg, format_clock, move_list, position_at, san_moves

# Validated pair (colour-blind safe on white): the human's guess and the model's estimate.
HUMAN_COLOR = "#f47230"
MODEL_COLOR = "#00b894"
INK = "#1f2328"


def _set_ply(key: str, value: int) -> None:
    st.session_state[key] = value


def game_viewer(
    moves_uci: Sequence[str], clocks: Sequence[float], key: str, flipped: bool = False
) -> int:
    """Board with buttons and a slider to step through the game; returns the shown half-move."""
    n = len(moves_uci)
    ply_key = f"{key}_ply"
    st.session_state.setdefault(ply_key, 0)
    ply = st.session_state[ply_key]
    position = position_at(moves_uci, clocks, ply)

    top, bottom = ("White", "Black") if flipped else ("Black", "White")
    clock = {"White": position.white_clock, "Black": position.black_clock}
    st.markdown(f"**{top}** · {format_clock(clock[top])}")
    st.image(board_svg(position, flipped=flipped), width=420)
    st.markdown(f"**{bottom}** · {format_clock(clock[bottom])}")

    buttons = st.columns(4)
    steps = [("⏮", 0), ("◀", max(ply - 1, 0)), ("▶", min(ply + 1, n)), ("⏭", n)]
    for column, (label, target) in zip(buttons, steps, strict=True):
        column.button(label, key=f"{key}_{label}", on_click=_set_ply, args=(ply_key, target),
                      width="stretch")
    st.slider("Half-move", 0, n, key=ply_key)

    with st.expander("Moves", expanded=False):
        san = san_moves(moves_uci)
        st.markdown(move_list(san))
    return ply


def rating_chart(rows: pd.DataFrame) -> alt.LayerChart:
    """One row per player: the model's 80% interval, its estimate, the guess and the truth.

    ``rows`` has ``player, true, guess, pred, q10, q90``.
    """
    labels = {"guess": "Your guess", "pred": "Model", "true": "Actual"}
    points = rows.melt(id_vars="player", value_vars=list(labels), var_name="what",
                       value_name="rating")
    points["label"] = points["what"].map(labels)
    y = alt.Y("player:N", title=None, scale=alt.Scale(domain=["White", "Black"]))
    low = min(rows["q10"].min(), points["rating"].min()) - 50
    high = max(rows["q90"].max(), points["rating"].max()) + 50
    x_scale = alt.Scale(domain=[low, high], nice=False)

    interval = alt.Chart(rows).mark_bar(color=MODEL_COLOR, opacity=0.25, height=14,
                                        cornerRadius=4).encode(
        y=y,
        x=alt.X("q10:Q", title="Rating", scale=x_scale),
        x2="q90:Q",
        tooltip=[alt.Tooltip("q10:Q", format=".0f", title="Model 10%"),
                 alt.Tooltip("q90:Q", format=".0f", title="Model 90%")],
    )
    domain = list(labels.values())
    marks = alt.Chart(points).mark_point(size=180, filled=True, stroke="white",
                                         strokeWidth=2, opacity=1).encode(
        y=y,
        x=alt.X("rating:Q", scale=x_scale),
        color=alt.Color("label:N", title=None, legend=alt.Legend(orient="top", symbolSize=140),
                        scale=alt.Scale(domain=domain, range=[HUMAN_COLOR, MODEL_COLOR, INK])),
        shape=alt.Shape("label:N", scale=alt.Scale(domain=domain,
                                                   range=["circle", "diamond", "triangle-down"])),
        tooltip=[alt.Tooltip("player:N", title="Player"), alt.Tooltip("label:N", title="Who"),
                 alt.Tooltip("rating:Q", format=".0f", title="Rating")],
    )
    return (interval + marks).properties(height=160)
