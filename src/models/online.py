"""Give a trained model the inputs of new games, computed on the fly.

When training, models read precomputed tables: LightGBM its feature files and the sequence
models the Stockfish evaluations of every game. A new game (the app, or a game cut after N
half-moves) is in none of them, so :func:`with_inputs` returns a copy of the model that
reads the inputs of the given games instead: the evaluations passed in and LightGBM
features computed from the moves. The original model is not modified.
"""

from __future__ import annotations

import copy

import polars as pl

from src.features.build import build_part, parts_for
from src.models.baseline import Model
from src.models.ensemble import EnsembleModel
from src.models.lgbm import LgbmModel
from src.models.sequence import SequenceModel


def needs_engine(model: Model) -> bool:
    """Whether the model uses Stockfish evaluations as inputs."""
    if isinstance(model, EnsembleModel):
        return any(needs_engine(member) for member in model.models_.values())
    if isinstance(model, SequenceModel):
        return model.use_engine
    if isinstance(model, LgbmModel):
        return "engine" in parts_for(model.groups)
    return False


def with_inputs(model: Model, games: pl.DataFrame, evals: pl.DataFrame | None) -> Model:
    """A copy of ``model`` that reads the inputs of ``games`` (and their ``evals``).

    ``evals`` has columns ``game_id, evals_cp`` (one value per position, as written by
    ``src.features.engine_eval``); it may be ``None`` if the model needs no engine.
    """
    if needs_engine(model) and evals is None:
        raise ValueError("this model needs Stockfish evaluations")
    if evals is not None:
        evals = evals.join(games.select("game_id"), on="game_id")
    online = copy.copy(model)
    if isinstance(model, EnsembleModel):
        online.models_ = {name: with_inputs(member, games, evals)
                          for name, member in model.models_.items()}
    elif isinstance(model, SequenceModel):
        if model.use_engine:
            online.evals_loader = lambda: evals
    elif isinstance(model, LgbmModel):
        features = build_part(games, "base")
        if "engine" in parts_for(model.groups):
            engine = build_part(games, "engine", evals)
            features = features.join(engine, on=["game_id", "color"], how="left")
        online.feature_loader = lambda parts: features
    else:
        raise TypeError(f"Cannot give new inputs to {type(model).__name__}")
    return online
