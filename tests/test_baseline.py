import polars as pl
import pytest

from src.evaluate import evaluate
from src.models.baseline import LinearBaseline, MeanBaseline


@pytest.fixture
def games():
    n = 200
    plies = [20 + i % 100 for i in range(n)]
    return pl.DataFrame(
        {
            "game_id": [f"g{i}" for i in range(n)],
            "speed": ["blitz", "rapid"] * (n // 2),
            "base_seconds": [180, 600] * (n // 2),
            "increment_seconds": [0, 5] * (n // 2),
            "num_plies": plies,
            # rating grows with game length, plus 100 points for rapid
            "white_elo": [1000 + 10 * p + 100 * (i % 2) for i, p in enumerate(plies)],
            "black_elo": [1020 + 10 * p + 100 * (i % 2) for i, p in enumerate(plies)],
            "sample_prob": 1.0,
        }
    )


def test_mean_baseline_predicts_the_mean_per_speed(games):
    predictions = MeanBaseline().fit(games).predict(games)
    blitz = games.filter(pl.col("speed") == "blitz")
    expected = (blitz["white_elo"].mean() + blitz["black_elo"].mean()) / 2
    first = predictions.filter(pl.col("game_id") == "g0")
    assert first["pred"].to_list() == pytest.approx([expected, expected])
    assert (first["q10"] < first["pred"]).all() and (first["pred"] < first["q90"]).all()


def test_mean_baseline_interval_covers_80_percent(games):
    metrics = evaluate(MeanBaseline().fit(games).predict(games), games)
    assert metrics["coverage_80"] == pytest.approx(0.8, abs=0.05)


def test_linear_baseline_learns_a_linear_rule(games):
    model = LinearBaseline(["speed", "num_plies"]).fit(games)
    metrics = evaluate(model.predict(games), games)
    assert metrics["mae"] < 15  # only the +-10 White/Black offset is left
