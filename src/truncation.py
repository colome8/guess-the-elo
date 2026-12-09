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

import copy

import polars as pl

from src.features.build import build_part, parts_for
from src.models.baseline import Model
from src.models.lgbm import LgbmModel
from src.models.sequence import SequenceModel

PLY_LISTS = ["moves_uci", "clocks", "evals_cp"]


def truncate_games(games: pl.DataFrame, max_plies: int) -> pl.DataFrame:
    """The games cut after their first ``max_plies`` half-moves."""
    lists = [pl.col(name).list.head(max_plies) for name in PLY_LISTS if name in games.columns]
    return games.with_columns(*lists, num_plies=pl.col("num_plies").clip(upper_bound=max_plies))


def truncate_evals(evals: pl.DataFrame, max_plies: int) -> pl.DataFrame:
    """Engine evaluations of the cut games: one per position, so ``max_plies + 1`` at most."""
    return evals.with_columns(pl.col("evals_cp").list.head(max_plies + 1))


def with_truncated_inputs(
    model: Model, games: pl.DataFrame, evals: pl.DataFrame, max_plies: int
) -> tuple[Model, pl.DataFrame]:
    """A copy of ``model`` that reads only the first ``max_plies`` half-moves of ``games``.

    Returns the copy and the cut games, ready for ``copy.predict(cut_games)``.
    """
    cut_games = truncate_games(games, max_plies)
    cut_evals = truncate_evals(evals.join(games.select("game_id"), on="game_id"), max_plies)
    cut_model = copy.copy(model)
    if isinstance(model, SequenceModel):
        cut_model.evals_loader = lambda: cut_evals
    elif isinstance(model, LgbmModel):
        features = build_part(cut_games, "base")
        if "engine" in parts_for(model.groups):
            engine = build_part(cut_games, "engine", cut_evals)
            features = features.join(engine, on=["game_id", "color"], how="left")
        cut_model.feature_loader = lambda parts: features
    else:
        raise TypeError(f"Cannot cut the inputs of {type(model).__name__}")
    return cut_model, cut_games
