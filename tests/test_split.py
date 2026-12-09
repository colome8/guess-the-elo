import itertools

import polars as pl
import pytest

from src import config
from src.data.split import (
    assign_player_sides,
    overlapping_players,
    random_game_split,
    split_games,
)

MONTHS = dict(test_months=["2026-11"], val_months=["2026-10"])


@pytest.fixture
def games():
    """200 players playing random pairings over three months (deterministic)."""
    rows = []
    players = [f"p{i:03d}" for i in range(200)]
    pairs = itertools.combinations(players, 2)
    for i, (white, black) in enumerate(itertools.islice(pairs, 0, None, 7)):
        month = ["2026-09", "2026-10", "2026-11"][i % 3]
        rows.append({"game_id": f"g{i:05d}", "month": month, "white_id": white, "black_id": black})
    # Two newcomers who only play in the test month, against each other.
    rows.append({"game_id": "new", "month": "2026-11", "white_id": "n1", "black_id": "n2"})
    return pl.DataFrame(rows)


def test_no_player_in_two_sets(games):
    splits = split_games(games, **MONTHS)
    assert overlapping_players(games, splits) == {"train-val": 0, "train-test": 0, "val-test": 0}
    assert set(splits["split"]) == {"train", "val", "test", "unused"}


def test_each_set_uses_its_months(games):
    splits = split_games(games, **MONTHS)
    months = splits.group_by("split").agg(pl.col("month").unique().sort())
    months = dict(months.iter_rows())
    assert months["test"] == ["2026-11"]
    assert months["val"] == ["2026-10"]
    assert "2026-11" not in months["train"]


def test_players_only_in_test_month_go_to_test(games):
    sides = dict(assign_player_sides(games, **MONTHS).iter_rows())
    assert sides["n1"] == sides["n2"] == "test"
    splits = dict(split_games(games, **MONTHS).select("game_id", "split").iter_rows())
    assert splits["new"] == "test"


def test_fractions_control_how_many_shared_players_go_to_test(games):
    none = assign_player_sides(games, **MONTHS, test_fraction=0.0, val_fraction=0.0)
    every = assign_player_sides(games, **MONTHS, test_fraction=1.0, val_fraction=0.0)
    assert set(none.filter(pl.col("side") == "test")["player_id"]) == {"n1", "n2"}
    test_month_players = set(
        pl.concat([games.filter(pl.col("month") == "2026-11")[c] for c in ("white_id", "black_id")])
    )
    assert set(every.filter(pl.col("side") == "test")["player_id"]) == test_month_players


def test_split_is_deterministic(games):
    assert split_games(games, **MONTHS).equals(split_games(games, **MONTHS))
    other_seed = split_games(games, **MONTHS, seed=7)
    assert not split_games(games, **MONTHS).equals(other_seed)


@pytest.mark.skipif(not config.SPLITS_PATH.exists(), reason="splits not built")
def test_saved_splits_have_no_shared_players():
    """Anti-leakage check on the real data: run after ``python -m src.data.split``."""
    from src.data.load import load_games

    splits = pl.read_parquet(config.SPLITS_PATH)
    games = load_games(splits["month"].unique().sort().to_list())
    assert not any(overlapping_players(games, splits).values())
    test_months = splits.filter(pl.col("split") == "test")["month"].unique().to_list()
    assert set(test_months) <= set(config.TEST_MONTHS)


def test_random_game_split_keeps_games_and_sizes_but_mixes_players(games):
    splits = split_games(games, **MONTHS)
    shuffled = random_game_split(splits)
    assert shuffled.select("game_id", "month").equals(splits.select("game_id", "month"))
    assert shuffled["split"].value_counts(sort=True).equals(splits["split"].value_counts(sort=True))
    unused = splits.filter(pl.col("split") == "unused")["game_id"]
    assert shuffled.filter(pl.col("game_id").is_in(unused.implode()))["split"].eq("unused").all()
    assert (shuffled["split"] != splits["split"]).any()
    # This is the leakage the real split prevents: players now appear in two sets.
    assert any(overlapping_players(games, shuffled).values())
