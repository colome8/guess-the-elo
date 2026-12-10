"""The single gate between the data and every model.

Models never read the games table directly: they ask for their input columns through
:func:`model_inputs`, which refuses forbidden columns (targets, anything derived from the
ratings, player identity) and, unless explicitly allowed, the outcome of the game.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import polars as pl

from src import config


def check_inputs(columns: Iterable[str], allow_outcome: bool = False) -> None:
    """Raise ``ValueError`` if any column must not be a model input."""
    columns = set(columns)
    forbidden = sorted(columns & set(config.FORBIDDEN_COLUMNS))
    if forbidden:
        raise ValueError(f"Forbidden model inputs: {forbidden}")
    outcome = sorted(columns & set(config.OUTCOME_COLUMNS))
    if outcome and not allow_outcome:
        raise ValueError(f"Outcome columns need allow_outcome=True: {outcome}")


def model_inputs(
    games: pl.DataFrame, columns: list[str], allow_outcome: bool = False
) -> pl.DataFrame:
    """The input columns of a model, after checking that none of them leaks the target."""
    check_inputs(columns, allow_outcome)
    return games.select(columns)


def targets(games: pl.DataFrame) -> np.ndarray:
    """Ratings to predict, shape ``(n_games, 2)``: White in column 0, Black in column 1."""
    return games.select(config.TARGET_COLUMNS).to_numpy().astype(float)


def player_keys(games: pl.DataFrame) -> pl.DataFrame:
    """One row per player of every game: ``game_id, color`` (0 White, 1 Black). No ratings."""
    return pl.concat(
        [games.select("game_id", color=pl.lit(color, pl.Int8)) for color in (0, 1)]
    )


def player_targets(games: pl.DataFrame) -> pl.DataFrame:
    """True rating of every player, one row each: ``game_id, color (0 White, 1 Black), elo``."""
    return pl.concat(
        [
            games.select("game_id", color=pl.lit(color, pl.Int8), elo=pl.col(column))
            for color, column in enumerate(config.TARGET_COLUMNS)
        ]
    )
