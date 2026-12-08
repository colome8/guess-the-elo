import polars as pl
import pytest

from src import config
from src.features.build import feature_columns
from src.models.baseline import LinearBaseline
from src.models.inputs import check_inputs, model_inputs, targets
from src.train import load_config


@pytest.mark.parametrize("column", config.FORBIDDEN_COLUMNS)
def test_forbidden_columns_are_refused(column):
    with pytest.raises(ValueError, match="Forbidden"):
        check_inputs(["speed", column])


def test_outcome_needs_explicit_permission():
    with pytest.raises(ValueError, match="allow_outcome"):
        check_inputs(["result"])
    check_inputs(["result"], allow_outcome=True)


@pytest.mark.parametrize("path", sorted(config.CONFIGS_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_no_config_uses_a_forbidden_feature(path):
    params = load_config(path.stem)
    groups = params.get("groups", [])
    columns = params.get("features", []) + feature_columns(groups)
    check_inputs(columns, allow_outcome="outcome" in groups)
    assert ("outcome" in groups) == ("outcome" in path.stem)  # outcome only in its experiment


def test_a_model_with_a_leaky_feature_cannot_be_trained():
    games = pl.DataFrame({"game_id": ["a"], "num_plies": [40], "white_elo": [1500],
                          "black_elo": [1520]})
    with pytest.raises(ValueError, match="Forbidden"):
        LinearBaseline(["num_plies", "white_elo"]).fit(games)


def test_model_inputs_and_targets():
    games = pl.DataFrame({"speed": ["blitz"], "white_elo": [1500], "black_elo": [1520]})
    assert model_inputs(games, ["speed"]).columns == ["speed"]
    assert targets(games).tolist() == [[1500.0, 1520.0]]
