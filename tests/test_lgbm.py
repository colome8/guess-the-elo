import numpy as np
import polars as pl
import pytest

from src.evaluate import evaluate
from src.features.build import FEATURE_GROUPS
from src.models.lgbm import LgbmModel

N_GAMES = 600
FAST = {"learning_rate": 0.2, "num_leaves": 7, "min_data_in_leaf": 20, "num_threads": 1}


@pytest.fixture
def data():
    """Games whose ratings depend on a clock feature and the opening, plus noise."""
    rng = np.random.default_rng(0)
    white = rng.uniform(800, 2400, N_GAMES).round()
    black = (white + rng.normal(0, 50, N_GAMES)).round()
    games = pl.DataFrame(
        {"game_id": [f"g{i}" for i in range(N_GAMES)], "white_elo": white, "black_elo": black}
    )
    rows = []
    for i, ratings in enumerate(zip(white, black, strict=True)):
        for color in (0, 1):
            row = {name: 0.0 for name in FEATURE_GROUPS["clock"]}
            row |= {"game_id": f"g{i}", "color": color, "speed": "blitz", "base_seconds": 180,
                    "increment_seconds": 0, "num_plies": 60, "eco": "B20" if i % 2 else "C50"}
            row["opening_time"] = 3000 / ratings[color] + rng.normal(0, 0.1)
            row["opp_opening_time"] = 3000 / ratings[1 - color] + rng.normal(0, 0.1)
            rows.append(row)
    features = pl.DataFrame(rows).with_columns(pl.col("color").cast(pl.Int8))
    return games, features


def make_model(features, **kwargs):
    return LgbmModel(["game", "opening", "clock"], FAST, num_boost_round=300,
                     feature_loader=lambda parts: features, **kwargs)


def test_learns_and_gives_ordered_quantiles(data):
    games, features = data
    train, val = games.head(500), games.tail(100)
    model = make_model(features).fit(train, val)
    predictions = model.predict(val)
    assert predictions.height == 200
    assert (predictions["q10"] <= predictions["pred"]).all()
    assert (predictions["pred"] <= predictions["q90"]).all()
    metrics = evaluate(predictions, val.with_columns(speed=pl.lit("blitz"), sample_prob=1.0))
    assert metrics["mae"] < 250  # vs ~400 for predicting the mean
    assert 0.5 < metrics["coverage_80"] <= 1.0


def test_early_stopping_uses_validation(data):
    games, features = data
    model = make_model(features).fit(games.head(500), games.tail(100))
    assert all(booster.num_trees() < 300 for booster in model.boosters_.values())
    assert model.describe()["n_features"] == len(model.feature_columns)


def test_unseen_categories_do_not_break_prediction(data):
    games, features = data
    model = make_model(features).fit(games.head(500))
    unseen = features.with_columns(eco=pl.lit("A00"))
    model.feature_loader = lambda parts: unseen
    assert model.predict(games.tail(10))["pred"].is_finite().all()


def test_missing_features_raise(data):
    games, features = data
    model = make_model(features)
    model.feature_loader = lambda parts: features.filter(pl.col("game_id") != "g0")
    with pytest.raises(ValueError, match="no features"):
        model.fit(games.head(10))
