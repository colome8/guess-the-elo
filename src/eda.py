"""Reusable computations for the exploratory data analysis notebook.

The sample is stratified (roughly the same number of games per rating bucket), so it does
not look like the Lichess population. Questions about the population use the weight
``1 / sample_prob``: a game kept with probability 0.02 stands for 50 games of the month.
Questions that compare behaviour *within* a rating level can use the sample as it is.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from src import config
from src.features.clock import player_clock_stats
from src.features.engine import player_engine_stats

COLORS = {0: "white", 1: "black"}


def with_population_weight(games: pl.DataFrame) -> pl.DataFrame:
    """Add ``weight = 1 / sample_prob`` (inverse probability weighting)."""
    return games.with_columns(weight=1 / pl.col("sample_prob"))


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Quantile of ``values`` where each value counts ``weight`` times."""
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, q * cumulative[-1])])


def players_long(games: pl.DataFrame) -> pl.DataFrame:
    """One row per player and game: rating, speed, color and the opponent's rating."""
    common = ["game_id", "speed", "base_seconds", "increment_seconds", "num_plies", "rating_bucket"]
    white = games.select(
        *common, elo=pl.col("white_elo"), opponent_elo=pl.col("black_elo"), color=pl.lit(0)
    )
    black = games.select(
        *common, elo=pl.col("black_elo"), opponent_elo=pl.col("white_elo"), color=pl.lit(1)
    )
    return pl.concat([white, black])


def clock_features(games: pl.DataFrame) -> pl.DataFrame:
    """Clock statistics of both players of every game (one row per player)."""
    rows = []
    columns = ["game_id", "speed", "base_seconds", "increment_seconds", "clocks"]
    elo_columns = ["white_elo", "black_elo"]
    for game in games.select(*columns, *elo_columns).iter_rows(named=True):
        for color in (0, 1):
            stats = player_clock_stats(
                game["clocks"], game["base_seconds"], game["increment_seconds"], color
            )
            rows.append(
                {
                    "game_id": game["game_id"],
                    "speed": game["speed"],
                    "base_seconds": game["base_seconds"],
                    "color": color,
                    "elo": game[elo_columns[color]],
                    **stats,
                }
            )
    return pl.DataFrame(rows)


def engine_features(evaluations: pl.DataFrame, games: pl.DataFrame) -> pl.DataFrame:
    """Engine statistics of both players for every (game, node limit) evaluation."""
    elos = games.select("game_id", "speed", "white_elo", "black_elo")
    rows = []
    for row in evaluations.join(elos, on="game_id").iter_rows(named=True):
        for color in (0, 1):
            rows.append(
                {
                    "game_id": row["game_id"],
                    "nodes": row["nodes"],
                    "speed": row["speed"],
                    "color": color,
                    "elo": row["white_elo"] if color == 0 else row["black_elo"],
                    **player_engine_stats(row["evals_cp"], color),
                }
            )
    return pl.DataFrame(rows)


def binned_summary(
    data: pl.DataFrame, value: str, by: str = "elo", bin_size: int = 100, group: str = "speed"
) -> pl.DataFrame:
    """Median and interquartile range of ``value`` per rating bin (and group)."""
    return (
        data.with_columns(bin=(pl.col(by) // bin_size * bin_size + bin_size / 2))
        .filter(pl.col(by).is_between(config.RATING_MIN, config.RATING_MAX - 1))
        .group_by(group, "bin")
        .agg(
            n=pl.len(),
            mean=pl.col(value).mean(),
            median=pl.col(value).median(),
            q25=pl.col(value).quantile(0.25),
            q75=pl.col(value).quantile(0.75),
        )
        .filter(pl.col("n") >= 30)
        .sort(group, "bin")
    )


def opening_family(opening: pl.Expr) -> pl.Expr:
    """``"Sicilian Defense: Najdorf Variation"`` -> ``"Sicilian Defense"``."""
    return opening.str.split(":").list.first().str.strip_chars()
