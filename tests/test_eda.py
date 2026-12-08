import numpy as np
import polars as pl
import pytest

from src.eda import (
    binned_summary,
    opening_family,
    players_long,
    weighted_quantile,
    with_population_weight,
)


@pytest.fixture
def games():
    return pl.DataFrame(
        {
            "game_id": ["a", "b"],
            "speed": ["blitz", "rapid"],
            "base_seconds": [180, 600],
            "increment_seconds": [0, 5],
            "num_plies": [40, 60],
            "rating_bucket": [1500, 2000],
            "white_elo": [1510, 2010],
            "black_elo": [1490, 2050],
            "sample_prob": [0.02, 1.0],
        }
    )


def test_population_weight_is_inverse_probability(games):
    assert with_population_weight(games)["weight"].to_list() == [50.0, 1.0]


def test_weighted_quantile():
    values, weights = np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 8.0])
    assert weighted_quantile(values, weights, 0.5) == 3.0
    assert weighted_quantile(values, np.ones(3), 0.5) == 2.0


def test_players_long_has_one_row_per_player(games):
    long = players_long(games)
    assert long.height == 4
    row = long.filter((pl.col("game_id") == "b") & (pl.col("color") == 1)).row(0, named=True)
    assert (row["elo"], row["opponent_elo"]) == (2050, 2010)


def test_binned_summary_drops_small_bins():
    data = pl.DataFrame({"speed": ["blitz"] * 40, "elo": [1510] * 30 + [1620] * 10, "x": 1.0})
    summary = binned_summary(data, "x")
    assert summary["bin"].to_list() == [1550.0]
    assert summary["n"].to_list() == [30]


def test_opening_family():
    names = pl.Series(["Sicilian Defense: Najdorf Variation", "King's Pawn Game"])
    families = pl.select(opening_family(pl.lit(names))).to_series().to_list()
    assert families == ["Sicilian Defense", "King's Pawn Game"]
