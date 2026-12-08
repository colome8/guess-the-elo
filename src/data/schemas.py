"""Data contracts for the processed datasets (validated with pandera)."""

from __future__ import annotations

import pandera.polars as pa
import polars as pl

from src import config

# Explicit Parquet/polars schema of the ingested games (one row per game).
GAMES_POLARS_SCHEMA = {
    "game_id": pl.String,
    "month": pl.String,
    "utc_datetime": pl.Datetime("us"),
    "speed": pl.String,
    "base_seconds": pl.Int64,
    "increment_seconds": pl.Int64,
    "eco": pl.String,
    "opening": pl.String,
    "result": pl.String,
    "termination": pl.String,
    "white_id": pl.String,  # hashed username, only used to split by player
    "black_id": pl.String,
    "white_elo": pl.Int64,  # target
    "black_elo": pl.Int64,  # target
    "rating_bucket": pl.Int64,  # sampling stratum (derived from the targets)
    "sample_prob": pl.Float64,  # probability of being sampled (for re-weighting)
    "num_plies": pl.Int64,
    "moves_uci": pl.List(pl.String),
    "clocks": pl.List(pl.Float64),  # seconds left after each half-move
    "evals_cp": pl.List(pl.Int64),  # Lichess %eval after each half-move, if available
    "has_eval": pl.Boolean,
}


class GamesSchema(pa.DataFrameModel):
    """Checks for the ingested games table."""

    game_id: str = pa.Field(unique=True)
    month: str = pa.Field(str_matches=r"^\d{4}-\d{2}$")
    speed: str = pa.Field(isin=list(config.ALLOWED_SPEEDS))
    base_seconds: int = pa.Field(ge=0)
    increment_seconds: int = pa.Field(ge=0)
    white_id: str
    black_id: str
    white_elo: int = pa.Field(ge=400, le=3500)
    black_elo: int = pa.Field(ge=400, le=3500)
    rating_bucket: int = pa.Field(ge=config.RATING_MIN, lt=config.RATING_MAX)
    sample_prob: float = pa.Field(gt=0, le=1)
    num_plies: int = pa.Field(ge=config.MIN_PLIES)

    @pa.dataframe_check
    def sequences_match_num_plies(cls, data: pa.PolarsData) -> pl.LazyFrame:
        """Moves, clocks and evals must have one entry per half-move."""
        n = pl.col("num_plies")
        return data.lazyframe.select(
            (pl.col("moves_uci").list.len() == n)
            & (pl.col("clocks").list.len() == n)
            & (pl.col("evals_cp").list.len() == n)
        )

    class Config:
        strict = False  # list columns are checked by the dataframe check above
