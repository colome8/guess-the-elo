"""Metrics shared by every model, so all of them are compared in exactly the same way.

Predictions are in *long* format, one row per player and game::

    game_id | color (0 = White, 1 = Black) | pred | q10 | q90

``pred`` is the point estimate and ``[q10, q90]`` the 80% prediction interval.

The test set is stratified (about the same number of games per rating level), so the main
metrics give every level the same weight. The ``*_population`` metrics re-weight each game by
``1 / sample_prob`` to describe a typical Lichess game instead.
"""

from __future__ import annotations

import numpy as np
import polars as pl

BUCKET_SIZE = 200  # rating buckets for the per-level error table


def predictions_frame(
    game_ids: list[str] | pl.Series, pred: np.ndarray, q10: np.ndarray, q90: np.ndarray
) -> pl.DataFrame:
    """Long-format predictions from ``(n_games, 2)`` arrays (column 0 White, column 1 Black)."""
    frames = [
        pl.DataFrame(
            {
                "game_id": game_ids,
                "color": color,
                "pred": pred[:, color],
                "q10": q10[:, color],
                "q90": q90[:, color],
            }
        )
        for color in (0, 1)
    ]
    return pl.concat(frames).with_columns(pl.col("color").cast(pl.Int8))


def player_truth(games: pl.DataFrame) -> pl.DataFrame:
    """True rating of every player: ``game_id, color, elo, speed, weight``."""
    common = ["game_id", "speed", pl.col("sample_prob").pow(-1).alias("weight")]
    return pl.concat(
        [
            games.select(*common, color=pl.lit(color, pl.Int8), elo=pl.col(column))
            for color, column in enumerate(["white_elo", "black_elo"])
        ]
    )


def _join(predictions: pl.DataFrame, games: pl.DataFrame) -> pl.DataFrame:
    joined = player_truth(games).join(predictions, on=["game_id", "color"], how="left")
    if joined["pred"].null_count():
        raise ValueError("Some players have no prediction")
    return joined.with_columns(
        error=pl.col("pred") - pl.col("elo"),
        covered=pl.col("elo").is_between(pl.col("q10"), pl.col("q90")),
        width=pl.col("q90") - pl.col("q10"),
    )


def _weighted_mean(values: pl.Series, weights: pl.Series) -> float:
    return float((values * weights).sum() / weights.sum())


def evaluate(predictions: pl.DataFrame, games: pl.DataFrame) -> dict[str, float]:
    """MAE, RMSE, R2, interval coverage and width, per speed and population-weighted."""
    data = _join(predictions, games)
    error, elo = data["error"], data["elo"]
    metrics = {
        "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "r2": float(1 - (error**2).sum() / ((elo - elo.mean()) ** 2).sum()),
        "bias": float(error.mean()),
        "coverage_80": float(data["covered"].mean()),
        "interval_width": float(data["width"].mean()),
        "mae_population": _weighted_mean(error.abs(), data["weight"]),
        "coverage_80_population": _weighted_mean(
            data["covered"].cast(pl.Float64), data["weight"]
        ),
    }
    for speed, group in data.group_by("speed"):
        metrics[f"mae_{speed[0]}"] = float(group["error"].abs().mean())
    return metrics


def error_by_bucket(
    predictions: pl.DataFrame, games: pl.DataFrame, bucket_size: int = BUCKET_SIZE
) -> pl.DataFrame:
    """Error per rating bucket of the player: ``bias`` < 0 means the model rates them too low."""
    data = _join(predictions, games).with_columns(
        bucket=pl.col("elo") // bucket_size * bucket_size
    )
    return (
        data.group_by("bucket")
        .agg(
            n=pl.len(),
            mae=pl.col("error").abs().mean(),
            bias=pl.col("error").mean(),
            coverage_80=pl.col("covered").mean(),
        )
        .sort("bucket")
    )
