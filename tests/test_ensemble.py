import polars as pl
import pytest

from src.models.ensemble import blend, fit_weights, weight_grid


def predictions(values, order=(0, 1, 2, 3)):
    """Predictions for 2 games x 2 colours, each quantile = value +- 100, in a given row order."""
    rows = [{"game_id": f"g{i // 2}", "color": i % 2, "pred": float(values[i]),
             "q10": values[i] - 100.0, "q90": values[i] + 100.0} for i in order]
    return pl.DataFrame(rows).with_columns(pl.col("color").cast(pl.Int8))


@pytest.fixture
def games():
    return pl.DataFrame({"game_id": ["g0", "g1"], "white_elo": [1000, 2000],
                         "black_elo": [1200, 1800], "speed": ["blitz", "rapid"],
                         "sample_prob": [1.0, 1.0]})


def test_blend_averages_each_quantile_by_player_row():
    a = predictions([1000, 1200, 2000, 1800])
    b = predictions([1200, 1000, 1800, 2000], order=(3, 2, 1, 0))  # other row order
    mixed = blend([a, b], [0.75, 0.25]).sort("game_id", "color")
    assert mixed["pred"].to_list() == [1050, 1150, 1950, 1850]
    assert (mixed["q10"] == mixed["pred"] - 100).all()
    assert (mixed["q90"] == mixed["pred"] + 100).all()


def test_blend_refuses_models_with_different_rows():
    with pytest.raises(ValueError):
        blend([predictions([1, 2, 3, 4]), predictions([1, 2, 3, 4]).head(3)], [0.5, 0.5])


def test_weight_grid_sums_to_one():
    grid = weight_grid(3, step=0.5)
    assert sorted(grid) == sorted([(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5),
                                   (0, 0.5, 0.5)])
    assert len(weight_grid(2)) == 11


def test_fit_weights_finds_the_mix_that_cancels_the_errors(games):
    too_low = predictions([900, 1100, 1900, 1700])   # every prediction 100 too low
    too_high = predictions([1100, 1300, 2100, 1900])  # every prediction 100 too high
    weights, mae = fit_weights([too_low, too_high], games)
    assert weights == (0.5, 0.5)
    assert mae == pytest.approx(0.0)


class Fixed:
    """A stand-in member model that always returns the same predictions."""

    def __init__(self, frame):
        self.frame = frame

    def predict(self, games):
        return self.frame


def test_ensemble_model_loads_members_fits_weights_and_pickles(games):
    import pickle

    from src.models.ensemble import EnsembleModel

    members = {"low": Fixed(predictions([900, 1100, 1900, 1700])),
               "high": Fixed(predictions([1100, 1300, 2100, 1900]))}
    model = EnsembleModel(["low", "high"], loader=members.__getitem__).fit(games, val=games)
    assert model.describe() == {"weights": {"low": 0.5, "high": 0.5}, "val_mae": 0.0}
    restored = pickle.loads(pickle.dumps(model))
    assert not hasattr(restored, "loader")
    assert restored.predict(games).sort("game_id", "color")["pred"].to_list() == [
        1000, 1200, 2000, 1800]
    with pytest.raises(ValueError):
        EnsembleModel(["low"], loader=members.__getitem__).fit(games)
