"""From a PGN to rating estimates: the inference path used by the app.

1. :func:`read_games` parses the PGN text and checks every game against the filters the
   models were trained with (blitz or rapid, standard chess, clocks, at least 20
   half-moves). Ratings in the headers are kept only to compare with; models never see them.
2. :func:`engine_evals` runs Stockfish on every position with the same node limit as in
   training (``config.ENGINE_NODES``).
3. :func:`predict` gives the model those inputs and returns, for each player, the median
   (``pred``) and the 80% interval (``q10``, ``q90``).
4. :func:`predict_by_move` repeats the prediction on the game cut after each half-move, all
   in one batch, to show how the estimate changes as the game goes on.

:func:`load_served_model` picks ``config.MAIN_MODEL`` when Stockfish is available and
``config.FALLBACK_MODEL`` (no engine inputs) otherwise.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import chess.engine
import polars as pl

from src import config
from src.data.filters import parse_time_control, speed_category
from src.data.ingest import player_id
from src.data.pgn import RawGame, iter_raw_games, parse_movetext
from src.features.engine import evaluate_game, open_engine
from src.models.baseline import Model
from src.models.online import needs_engine, with_inputs
from src.models.storage import load_model
from src.truncation import cut_copies, split_cut_id

EVALS_SCHEMA = {"game_id": pl.String, "evals_cp": pl.List(pl.Int64)}

REJECT_MESSAGES = {
    "variant": "Only standard chess from the initial position is supported.",
    "bot": "Games with a BOT account are not supported (the models learned from humans).",
    "no_time_control": "The game has no time control (correspondence or unlimited).",
    "speed": "Only blitz and rapid games are supported (the models were trained on them).",
    "no_clock": "The PGN has no clock times ([%clk ...]); export it from Lichess with clocks.",
    "too_short": f"The game is too short: at least {config.MIN_PLIES} half-moves are needed.",
    "illegal": "The moves could not be read (illegal move or variations in the PGN).",
}


class InvalidGame(ValueError):
    """A game the models cannot rate; ``reason`` is a key of ``REJECT_MESSAGES``."""

    def __init__(self, reason: str, game_id: str = "") -> None:
        super().__init__(REJECT_MESSAGES[reason])
        self.reason = reason
        self.game_id = game_id


@dataclass
class ReadResult:
    games: pl.DataFrame  # one row per valid game, in the schema of the processed games
    rejected: list[InvalidGame]  # one per game that cannot be rated


def _rating(value: str | None) -> int | None:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None  # missing or "?"


def game_row(game: RawGame) -> dict:
    """One row like those of the training data, or ``InvalidGame`` if it cannot be rated."""
    headers = game.headers
    game_id = headers.get("Site", "").rsplit("/", 1)[-1]
    if not game_id or not game_id.isalnum():
        game_id = hashlib.blake2b(game.movetext.encode(), digest_size=6).hexdigest()
    if headers.get("Variant", "Standard") != "Standard" or "FEN" in headers:
        raise InvalidGame("variant", game_id)
    if any(headers.get(f"{side}Title") in config.EXCLUDED_TITLES for side in ("White", "Black")):
        raise InvalidGame("bot", game_id)
    time_control = parse_time_control(headers.get("TimeControl", ""))
    if time_control is None:
        raise InvalidGame("no_time_control", game_id)
    speed = speed_category(*time_control)
    if speed not in config.ALLOWED_SPEEDS:
        raise InvalidGame("speed", game_id)
    try:
        moves = parse_movetext(game.movetext)
    except ValueError as error:
        raise InvalidGame("illegal", game_id) from error
    if len(moves.uci) < config.MIN_PLIES:
        raise InvalidGame("too_short", game_id)
    if any(clock is None for clock in moves.clocks):
        raise InvalidGame("no_clock", game_id)
    return {
        "game_id": game_id,
        "speed": speed,
        "base_seconds": time_control[0],
        "increment_seconds": time_control[1],
        "eco": headers.get("ECO"),
        "opening": headers.get("Opening"),
        "result": headers.get("Result"),
        "termination": headers.get("Termination"),
        "white_id": player_id(headers.get("White", "")),
        "black_id": player_id(headers.get("Black", "")),
        "white_elo": _rating(headers.get("WhiteElo")),  # for comparison only
        "black_elo": _rating(headers.get("BlackElo")),
        "num_plies": len(moves.uci),
        "moves_uci": moves.uci,
        "clocks": moves.clocks,
    }


GAME_SCHEMA = {
    "game_id": pl.String, "speed": pl.String, "base_seconds": pl.Int64,
    "increment_seconds": pl.Int64, "eco": pl.String, "opening": pl.String, "result": pl.String,
    "termination": pl.String, "white_id": pl.String, "black_id": pl.String,
    "white_elo": pl.Int64, "black_elo": pl.Int64, "num_plies": pl.Int64,
    "moves_uci": pl.List(pl.String), "clocks": pl.List(pl.Float64),
}


def read_games(pgn_text: str) -> ReadResult:
    """Every game of a PGN text; games that cannot be rated are listed in ``rejected``."""
    rows, rejected = [], []
    for game in iter_raw_games(pgn_text.splitlines()):
        try:
            rows.append(game_row(game))
        except InvalidGame as error:
            rejected.append(error)
    return ReadResult(pl.DataFrame(rows, schema=GAME_SCHEMA), rejected)


def read_game(pgn_text: str) -> pl.DataFrame:
    """The single game of a PGN text, as a one-row frame; raises ``InvalidGame``."""
    games = list(iter_raw_games(pgn_text.splitlines()))
    if len(games) != 1:
        raise ValueError(f"Expected one game, found {len(games)}")
    return pl.DataFrame([game_row(games[0])], schema=GAME_SCHEMA)


def stockfish_available(path: Path | None = None) -> bool:
    return (path or config.STOCKFISH_PATH).is_file()


def engine_evals(
    games: pl.DataFrame,
    engine: chess.engine.SimpleEngine | None = None,
    nodes: int = config.ENGINE_NODES,
) -> pl.DataFrame:
    """Stockfish evaluation of every position of every game: ``game_id, evals_cp``."""
    own_engine = engine is None
    engine = engine or open_engine()
    try:
        rows = [
            {"game_id": game_id, "evals_cp": evaluate_game(engine, list(moves), nodes)}
            for game_id, moves in games.select("game_id", "moves_uci").iter_rows()
        ]
    finally:
        if own_engine:
            engine.quit()
    return pl.DataFrame(rows, schema=EVALS_SCHEMA)


def load_served_model(use_engine: bool | None = None) -> tuple[str, Model]:
    """``(name, model)`` of the model to serve: the main one if Stockfish can be used."""
    if use_engine is None:
        use_engine = stockfish_available()
    name = config.MAIN_MODEL if use_engine else config.FALLBACK_MODEL
    return name, load_model(name)


def predict(model: Model, games: pl.DataFrame, evals: pl.DataFrame | None) -> pl.DataFrame:
    """``game_id, color, pred, q10, q90`` for both players of every game."""
    return with_inputs(model, games, evals).predict(games)


def predict_by_move(
    model: Model,
    game: pl.DataFrame,
    evals: pl.DataFrame | None,
    start: int = config.MIN_PLIES,
    step: int = 1,
) -> pl.DataFrame:
    """The estimate after every ``step`` half-moves of a one-game frame, from ``start`` on.

    Columns ``plies, color, pred, q10, q90``; the last row of each colour uses the whole game.
    """
    if game.height != 1:
        raise ValueError("predict_by_move expects one game")
    n_plies = game["num_plies"][0]
    lengths = sorted({*range(min(start, n_plies), n_plies + 1, step), n_plies})
    cut_games, cut_evals = cut_copies(game, evals, lengths)
    if needs_engine(model) and cut_evals is None:
        raise ValueError("this model needs Stockfish evaluations")
    predictions = with_inputs(model, cut_games, cut_evals).predict(cut_games)
    return (
        split_cut_id(predictions)
        .select("plies", "color", "pred", "q10", "q90")
        .sort("color", "plies")
    )
