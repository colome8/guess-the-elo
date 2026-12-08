"""Baselines: the scores every real model has to beat clearly.

* :class:`MeanBaseline` ignores the moves: it predicts the average training rating of the
  time control (blitz or rapid). Its 80% interval is the 10th-90th percentile of the
  training ratings.
* :class:`LinearBaseline` is a linear regression on trivial game-level information (time
  control and number of half-moves). Its interval adds the 10th and 90th percentiles of the
  training residuals to the prediction.

Neither of them sees the result of the game (see ``config.OUTCOME_COLUMNS``).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import polars as pl
from sklearn.linear_model import LinearRegression

from src.evaluate import predictions_frame
from src.models.inputs import model_inputs, targets


class Model(Protocol):
    def fit(self, games: pl.DataFrame, val: pl.DataFrame | None = None) -> Model: ...

    def predict(self, games: pl.DataFrame) -> pl.DataFrame: ...

    def describe(self) -> dict: ...


class MeanBaseline:
    """Mean training rating (and 10th/90th percentiles) per time control."""

    feature_columns = ["speed"]

    def fit(self, games: pl.DataFrame, val: pl.DataFrame | None = None) -> MeanBaseline:
        inputs = model_inputs(games, self.feature_columns)
        ratings = targets(games)
        self.stats_: dict[str, tuple[float, float, float]] = {}
        for speed in inputs["speed"].unique().to_list():
            values = ratings[(inputs["speed"] == speed).to_numpy()].ravel()
            self.stats_[speed] = (
                float(values.mean()),
                float(np.quantile(values, 0.1)),
                float(np.quantile(values, 0.9)),
            )
        return self

    def predict(self, games: pl.DataFrame) -> pl.DataFrame:
        speeds = model_inputs(games, self.feature_columns)["speed"].to_list()
        stats = np.array([self.stats_[speed] for speed in speeds])  # (n, 3)
        pred, q10, q90 = (np.repeat(stats[:, [i]], 2, axis=1) for i in range(3))
        return predictions_frame(games["game_id"], pred, q10, q90)

    def describe(self) -> dict:
        """What was learned: mean and 10th/90th percentile rating per time control."""
        return {
            speed: dict(zip(("mean", "q10", "q90"), stats, strict=True))
            for speed, stats in sorted(self.stats_.items())
        }


class LinearBaseline:
    """Linear regression of both ratings on trivial game-level information."""

    def __init__(self, feature_columns: list[str]) -> None:
        self.feature_columns = feature_columns

    def _design(self, games: pl.DataFrame) -> np.ndarray:
        inputs = model_inputs(games, self.feature_columns)
        if "speed" in inputs.columns:
            inputs = inputs.with_columns(speed=(pl.col("speed") == "rapid").cast(pl.Float64))
        return inputs.to_numpy().astype(float)

    def fit(self, games: pl.DataFrame, val: pl.DataFrame | None = None) -> LinearBaseline:
        x, y = self._design(games), targets(games)
        self.regression_ = LinearRegression().fit(x, y)
        residuals = y - self.regression_.predict(x)
        self.residual_q10_ = np.quantile(residuals, 0.1, axis=0)
        self.residual_q90_ = np.quantile(residuals, 0.9, axis=0)
        return self

    def predict(self, games: pl.DataFrame) -> pl.DataFrame:
        pred = self.regression_.predict(self._design(games))
        return predictions_frame(
            games["game_id"], pred, pred + self.residual_q10_, pred + self.residual_q90_
        )

    def describe(self) -> dict:
        """What was learned: coefficients per target and residual quantiles."""
        return {
            target: {
                "intercept": float(self.regression_.intercept_[i]),
                "coefficients": dict(
                    zip(self.feature_columns, self.regression_.coef_[i].tolist(), strict=True)
                ),
                "residual_q10": float(self.residual_q10_[i]),
                "residual_q90": float(self.residual_q90_[i]),
            }
            for i, target in enumerate(("white", "black"))
        }
