"""Streamlit pieces shared by the pages: the board viewer and the rating comparison chart."""

from __future__ import annotations

from collections.abc import Sequence

import altair as alt
import pandas as pd
import streamlit as st

from src.replay import (
    board_svg,
    format_clock,
    format_eval,
    move_list,
    position_at,
    san_moves,
    white_share,
)

# Validated pair (colour-blind safe on white): the human's guess and the model's estimate.
HUMAN_COLOR = "#f47230"
MODEL_COLOR = "#00b894"
INK = "#1f2328"


# Phone layout (Streamlit stacks columns below 640px). Desktop is left untouched.
MOBILE_CSS = """
<style>
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding-top: 2.5rem; }
  h1 { font-size: 2rem !important; }
  /* Scoreboards: a 2x2 grid of small numbers instead of four stacked rows. */
  .st-key-scoreboard [data-testid="stHorizontalBlock"] {
    flex-wrap: wrap !important; gap: 0.5rem 1rem !important;
  }
  .st-key-scoreboard [data-testid="stColumn"] {
    flex: 1 1 calc(50% - 1rem) !important; min-width: calc(50% - 1rem) !important;
  }
  .st-key-scoreboard [data-testid="stMetricValue"] { font-size: 1.5rem; }
  .st-key-scoreboard [data-testid="stMetricLabel"] p { font-size: 0.8rem; }
  /* Chart and table toolbars sit on top of the content on touch screens. */
  [data-testid="stElementToolbar"] { display: none; }
}
</style>
"""


def mobile_styles() -> None:
    """Add the phone layout rules to the page (call once per run, before the page)."""
    st.html(MOBILE_CSS)


def _set_ply(key: str, value: int) -> None:
    st.session_state[key] = value


BOARD_SIZE = 420


BAR_WIDTH = 24
BAR_GAP = 8


def with_eval_bar(board: str, eval_cp: int, flipped: bool = False) -> str:
    """The board SVG with a Lichess-like evaluation bar on its left, as one SVG.

    White's share of the bar follows White's winning chances; the number sits at the end of
    the side that is better.
    """
    size = BOARD_SIZE
    white = white_share(eval_cp) * size
    white_y = 0 if flipped else size - white
    white_better = eval_cp >= 0
    at_top = white_better == flipped
    text_y = 14 if at_top else size - 6
    color = "#222" if white_better else "#f0f0f0"
    offset = BAR_WIDTH + BAR_GAP
    nested = board.replace("<svg ", f'<svg x="{offset}" y="0" ', 1)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{size + offset}" height="{size}" viewBox="0 0 {size + offset} {size}">'
        f'<rect width="{BAR_WIDTH}" height="{size}" rx="4" fill="#3a3a3a"/>'
        f'<rect y="{white_y:.1f}" width="{BAR_WIDTH}" height="{white:.1f}" rx="4" fill="#f0f0f0"/>'
        f'<text x="{BAR_WIDTH / 2}" y="{text_y}" text-anchor="middle" font-family="sans-serif" '
        f'font-size="10" font-weight="600" fill="{color}">{format_eval(eval_cp)}</text>'
        f"<title>Stockfish evaluation</title>{nested}</svg>"
    )


def game_viewer(
    moves_uci: Sequence[str],
    clocks: Sequence[float],
    key: str,
    flipped: bool = False,
    evals: Sequence[int] | None = None,
) -> int:
    """Board with buttons and a slider to step through the game; returns the shown half-move.

    With ``evals`` (one per position), an evaluation bar is drawn next to the board.
    """
    n = len(moves_uci)
    ply_key = f"{key}_ply"
    st.session_state.setdefault(ply_key, 0)
    ply = st.session_state[ply_key]
    position = position_at(moves_uci, clocks, ply)

    top, bottom = ("White", "Black") if flipped else ("Black", "White")
    clock = {"White": position.white_clock, "Black": position.black_clock}
    st.markdown(f"**{top}** · {format_clock(clock[top])}")
    board = board_svg(position, size=BOARD_SIZE, flipped=flipped)
    if evals is not None:
        board = with_eval_bar(board, evals[ply], flipped)
    st.image(board)
    st.markdown(f"**{bottom}** · {format_clock(clock[bottom])}")

    # A horizontal container keeps the four buttons in one row on phones too (columns stack).
    buttons = st.container(horizontal=True, wrap=False, gap="small")
    steps = [("⏮", 0), ("◀", max(ply - 1, 0)), ("▶", min(ply + 1, n)), ("⏭", n)]
    for label, target in steps:
        buttons.button(label, key=f"{key}_{label}", on_click=_set_ply, args=(ply_key, target),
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


# Validated pair for the two players' curves (White's colour cannot be white on a white page).
PLAYER_COLORS = {"White": "#f47230", "Black": "#6a4ce2"}


def curve_chart(
    curve: pd.DataFrame, actual: dict[str, int | None], current_ply: int
) -> alt.LayerChart:
    """Estimate of each player after every half-move, with its 80% band.

    ``curve`` has ``plies, player, pred, q10, q90``; ``actual`` maps the player to the Lichess
    rating (dashed line) or ``None``; a grey rule marks the half-move shown on the board.
    """
    color = alt.Color(
        "player:N", title=None, legend=alt.Legend(orient="top", symbolOpacity=1),
        scale=alt.Scale(domain=list(PLAYER_COLORS), range=list(PLAYER_COLORS.values())),
    )
    x = alt.X("plies:Q", title="Half-moves seen", scale=alt.Scale(nice=False))
    base = alt.Chart(curve)
    band = base.mark_area(opacity=0.15).encode(
        x=x, y=alt.Y("q10:Q", title="Estimated rating", scale=alt.Scale(zero=False)),
        y2="q90:Q", color=color,
    )
    line = base.mark_line(strokeWidth=2).encode(x=x, y="pred:Q", color=color)
    hover = base.mark_point(size=60, filled=True, opacity=0).encode(
        x=x, y="pred:Q", color=color,
        tooltip=[alt.Tooltip("player:N", title="Player"),
                 alt.Tooltip("plies:Q", title="Half-moves"),
                 alt.Tooltip("pred:Q", format=".0f", title="Estimate"),
                 alt.Tooltip("q10:Q", format=".0f", title="10%"),
                 alt.Tooltip("q90:Q", format=".0f", title="90%")],
    )
    layers = [band, line, hover]
    known = pd.DataFrame(
        [{"player": p, "rating": r} for p, r in actual.items() if r is not None]
    )
    if not known.empty:
        layers.append(
            alt.Chart(known).mark_rule(strokeDash=[6, 4], strokeWidth=1.5).encode(
                y="rating:Q", color=color,
                tooltip=[alt.Tooltip("player:N", title="Player"),
                         alt.Tooltip("rating:Q", title="Lichess rating")],
            )
        )
    shown = max(current_ply, int(curve["plies"].min()))
    layers.append(
        alt.Chart(pd.DataFrame({"plies": [shown]}))
        .mark_rule(color="#8a8f98", strokeWidth=1).encode(x="plies:Q")
    )
    return alt.layer(*layers).properties(height=300)


def user_games_chart(games: pd.DataFrame) -> alt.LayerChart:
    """Each game, oldest to newest: the model's estimate with its 80% interval, and the
    user's Lichess rating at the time. ``games`` has ``number, date, speed, opponent, pred,
    q10, q90, actual``."""
    x = alt.X("number:O", title="Game (oldest → newest)", axis=alt.Axis(labelAngle=0))
    y_scale = alt.Scale(zero=False)
    tooltip = [alt.Tooltip("date:N", title="Date"), alt.Tooltip("speed:N", title="Speed"),
               alt.Tooltip("opponent:N", title="Opponent"),
               alt.Tooltip("pred:Q", format=".0f", title="Estimate"),
               alt.Tooltip("q10:Q", format=".0f", title="10%"),
               alt.Tooltip("q90:Q", format=".0f", title="90%"),
               alt.Tooltip("actual:Q", title="Lichess rating")]
    interval = alt.Chart(games).mark_rule(color=MODEL_COLOR, strokeWidth=3, opacity=0.35).encode(
        x=x, y=alt.Y("q10:Q", title="Rating", scale=y_scale), y2="q90:Q", tooltip=tooltip,
    )
    long = games.melt(id_vars=["number", "date", "speed", "opponent", "q10", "q90"],
                      value_vars=["pred", "actual"], var_name="what", value_name="rating")
    long["label"] = long["what"].map({"pred": "Model estimate", "actual": "Lichess rating"})
    domain = ["Model estimate", "Lichess rating"]
    points = alt.Chart(long).mark_point(size=90, filled=True, opacity=1, stroke="white",
                                        strokeWidth=1.5).encode(
        x=x, y=alt.Y("rating:Q", scale=y_scale),
        color=alt.Color("label:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=domain, range=[MODEL_COLOR, INK])),
        shape=alt.Shape("label:N", scale=alt.Scale(domain=domain,
                                                   range=["diamond", "circle"])),
        tooltip=[alt.Tooltip("label:N", title=" "),
                 alt.Tooltip("rating:Q", format=".0f", title="Rating"),
                 alt.Tooltip("date:N", title="Date"), alt.Tooltip("opponent:N", title="Opponent")],
    )
    return (interval + points).properties(height=320)
