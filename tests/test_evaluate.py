import numpy as np
import polars as pl
import pytest

from src.evaluate import error_by_bucket, evaluate, predictions_frame


@pytest.fixture
def games():
    return pl.DataFrame(
        {
            "game_id": ["a", "b"],
            "speed": ["blitz", "rapid"],
            "white_elo": [1000, 2000],
            "black_elo": [1100, 2100],
            "sample_prob": [0.5, 1.0],
        }
    )


def test_predictions_frame_is_long():
    pred = np.array([[1.0, 2.0], [3.0, 4.0]])
    frame = predictions_frame(["a", "b"], pred, pred - 1, pred + 1)
    assert frame.height == 4
    assert frame.filter(pl.col("color") == 1)["pred"].to_list() == [2.0, 4.0]


def test_perfect_predictions(games):
    truth = games.select("white_elo", "black_elo").to_numpy().astype(float)
    metrics = evaluate(predictions_frame(games["game_id"], truth, truth, truth), games)
    assert metrics["mae"] == 0
    assert metrics["r2"] == 1
    assert metrics["coverage_80"] == 1


def test_metrics_values(games):
    pred = np.full((2, 2), 1500.0)
    metrics = evaluate(predictions_frame(games["game_id"], pred, pred - 100, pred + 100), games)
    # errors: 500, 400, -500, -600
    assert metrics["mae"] == 500
    assert metrics["bias"] == -50
    assert metrics["coverage_80"] == 0
    assert metrics["interval_width"] == 200
    assert metrics["mae_blitz"] == 450
    # game "a" (errors 500, 400) weighs 2, game "b" (500, 600) weighs 1
    assert metrics["mae_population"] == pytest.approx((2 * 900 + 1100) / 6)


def test_missing_predictions_raise(games):
    pred = np.zeros((1, 2))
    with pytest.raises(ValueError, match="no prediction"):
        evaluate(predictions_frame(["a"], pred, pred, pred), games)


def test_error_by_bucket(games):
    pred = np.full((2, 2), 1500.0)
    table = error_by_bucket(predictions_frame(games["game_id"], pred, pred, pred), games)
    assert table["bucket"].to_list() == [1000, 2000]
    assert table["bias"].to_list() == [450, -550]
