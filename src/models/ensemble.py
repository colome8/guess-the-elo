"""Weighted average of the predictions of several models, with weights chosen on validation.

Different models make different mistakes (LightGBM reads aggregated features, the GRU reads
the sequence), so averaging them cancels part of the error. Each quantile is averaged
separately: ``q10 = w1 * q10_model1 + w2 * q10_model2 + ...``. The weights are non-negative,
add up to 1 and are searched on a grid (steps of 0.1) by validation MAE; the test set is
never used to choose them.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence

import polars as pl

from src.evaluate import evaluate
from src.models.baseline import Model

KEYS = ["game_id", "color"]
COLUMNS = ["q10", "pred", "q90"]


def blend(predictions: Sequence[pl.DataFrame], weights: Sequence[float]) -> pl.DataFrame:
    """Weighted average, column by column, of predictions of the same player rows."""
    if len(predictions) != len(weights):
        raise ValueError("one weight per model")
    base = predictions[0].select(KEYS)
    aligned = [base.join(p, on=KEYS, how="left") for p in predictions]
    if any(frame[COLUMNS].null_count().sum_horizontal().item() for frame in aligned):
        raise ValueError("the models do not predict the same player rows")
    return base.with_columns(
        sum(w * frame[c] for w, frame in zip(weights, aligned, strict=True)).alias(c)
        for c in COLUMNS
    ).select(*KEYS, "pred", "q10", "q90")


def weight_grid(n_models: int, step: float = 0.1) -> list[tuple[float, ...]]:
    """All ``n_models`` non-negative weights, multiples of ``step``, that add up to 1."""
    units = round(1 / step)
    return [
        tuple(round(k * step, 10) for k in combo)
        for combo in itertools.product(range(units + 1), repeat=n_models)
        if sum(combo) == units
    ]


def fit_weights(
    predictions: Sequence[pl.DataFrame], games: pl.DataFrame, step: float = 0.1
) -> tuple[tuple[float, ...], float]:
    """Weights with the lowest MAE on ``games`` (validation) and that MAE."""
    scores = {w: evaluate(blend(predictions, w), games)["mae"]
              for w in weight_grid(len(predictions), step)}
    best = min(scores, key=scores.get)
    return best, scores[best]


class EnsembleModel:
    """A blend of already trained models, behind the usual ``fit``/``predict`` interface.

    ``fit`` does not train the members (each one is trained and saved on its own); it loads
    them by config name with ``loader`` and chooses the weights on ``val``. The fitted
    ensemble keeps the member models inside, so one pickle is enough to serve it.
    """

    def __init__(
        self, members: Sequence[str], loader: Callable[[str], Model], step: float = 0.1
    ) -> None:
        self.members = list(members)
        self.loader = loader
        self.step = step

    def fit(self, games: pl.DataFrame, val: pl.DataFrame | None = None) -> EnsembleModel:
        if val is None:
            raise ValueError("the ensemble weights are chosen on validation games")
        self.models_ = {name: self.loader(name) for name in self.members}
        val_predictions = [model.predict(val) for model in self.models_.values()]
        self.weights_, self.val_mae_ = fit_weights(val_predictions, val, self.step)
        return self

    def predict(self, games: pl.DataFrame) -> pl.DataFrame:
        return blend([model.predict(games) for model in self.models_.values()], self.weights_)

    def describe(self) -> dict:
        return {
            "weights": dict(zip(self.members, self.weights_, strict=True)),
            "val_mae": self.val_mae_,
        }

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state.pop("loader", None)  # only needed to fit; often a function of the train script
        return state
