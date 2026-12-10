"""How much of a game does a model need to see? Predict from the first N half-moves only.

The models are trained on whole games; here they are applied, unchanged, to games cut after
``max_plies`` half-moves: the moves, the clocks and the engine evaluations after the cut are
dropped, and the features of LightGBM are recomputed from what is left. This answers the
question of the app ("how good is the guess after 10 moves?") for the models we have; a model
trained on cut games could do somewhat better at short lengths.

Two inputs are not cut: the opening name and ECO code (Lichess computes them from the
start of the game, usually within the first 10-15 moves) and the result, which the main
models do not use.
"""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from src.models.baseline import Model
from src.models.online import with_inputs

PLY_LISTS = ["moves_uci", "clocks", "evals_cp"]
CUT_SEPARATOR = "@"  # game ids of cut copies: "<game_id>@<half-moves kept>"


def truncate_games(games: pl.DataFrame, max_plies: int) -> pl.DataFrame:
    """The games cut after their first ``max_plies`` half-moves."""
    lists = [pl.col(name).list.head(max_plies) for name in PLY_LISTS if name in games.columns]
    return games.with_columns(*lists, num_plies=pl.col("num_plies").clip(upper_bound=max_plies))


def truncate_evals(evals: pl.DataFrame, max_plies: int) -> pl.DataFrame:
    """Engine evaluations of the cut games: one per position, so ``max_plies + 1`` at most."""
    return evals.with_columns(pl.col("evals_cp").list.head(max_plies + 1))


def with_truncated_inputs(
    model: Model, games: pl.DataFrame, evals: pl.DataFrame | None, max_plies: int
) -> tuple[Model, pl.DataFrame]:
    """A copy of ``model`` that reads only the first ``max_plies`` half-moves of ``games``.

    Returns the copy and the cut games, ready for ``copy.predict(cut_games)``.
    """
    cut_games = truncate_games(games, max_plies)
    cut_evals = None if evals is None else truncate_evals(evals, max_plies)
    return with_inputs(model, cut_games, cut_evals), cut_games


def cut_copies(
    games: pl.DataFrame, evals: pl.DataFrame | None, lengths: Sequence[int]
) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """One copy of every game per length in ``lengths``, cut after that many half-moves.

    Copies get the id ``"<game_id>@<length>"`` so that all of them can be predicted in a
    single batch (e.g. the estimate after every move of a game, in the app).
    """
    def renamed(frame: pl.DataFrame, n: int) -> pl.DataFrame:
        return frame.with_columns(game_id=pl.col("game_id") + f"{CUT_SEPARATOR}{n}")

    cut_games = pl.concat([renamed(truncate_games(games, n), n) for n in lengths])
    cut_evals = None
    if evals is not None:
        cut_evals = pl.concat([renamed(truncate_evals(evals, n), n) for n in lengths])
    return cut_games, cut_evals


def split_cut_id(predictions: pl.DataFrame) -> pl.DataFrame:
    """Turn ``"<game_id>@<length>"`` back into the columns ``game_id`` and ``plies``."""
    parts = pl.col("game_id").str.split_exact(CUT_SEPARATOR, 1)
    return predictions.with_columns(
        game_id=parts.struct.field("field_0"),
        plies=parts.struct.field("field_1").cast(pl.Int64),
    )
