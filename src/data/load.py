"""Load the processed (sampled and validated) games."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from src import config


def load_games(
    months: list[str] | None = None, processed_dir: Path = config.PROCESSED_DIR
) -> pl.DataFrame:
    """Games of the given months (default: the train/validation months)."""
    months = months or config.TRAIN_VAL_MONTHS
    return pl.concat(
        [pl.read_parquet(processed_dir / month / "window_*.parquet") for month in months]
    )
