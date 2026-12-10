"""Everything the game page shows about one game, computed in one call."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import polars as pl

from src.data.pgn import iter_raw_games
from src.models.baseline import Model
from src.models.online import needs_engine
from src.predict import predict, predict_by_move, read_game


@dataclass
class Analysis:
    model_name: str
    game: pl.DataFrame  # one row, schema of predict.GAME_SCHEMA
    names: dict[str, str]  # "white"/"black" -> Lichess username (display only)
    evals: list[int] | None  # our Stockfish evaluation of every position, if computed
    estimates: pl.DataFrame  # color, pred, q10, q90 (0 White, 1 Black)
    curve: pl.DataFrame  # plies, color, pred, q10, q90: the estimate after each half-move

    @property
    def row(self) -> dict:
        return self.game.row(0, named=True)


def analyze(
    pgn: str,
    model: Model,
    model_name: str,
    evaluate: Callable[[pl.DataFrame], pl.DataFrame],
) -> Analysis:
    """Read, evaluate and rate one game; ``read_game`` raises ``InvalidGame`` if it can't be.

    ``evaluate`` returns ``game_id, evals_cp`` (e.g. ``predict.engine_evals``); it is only
    called when the model uses engine inputs.
    """
    game = read_game(pgn)
    headers = next(iter_raw_games(pgn.splitlines())).headers
    evals = evaluate(game) if needs_engine(model) else None
    estimates = predict(model, game, evals).select("color", "pred", "q10", "q90").sort("color")
    return Analysis(
        model_name=model_name,
        game=game,
        names={"white": headers.get("White", "?"), "black": headers.get("Black", "?")},
        evals=evals["evals_cp"][0].to_list() if evals is not None else None,
        estimates=estimates,
        curve=predict_by_move(model, game, evals),
    )
