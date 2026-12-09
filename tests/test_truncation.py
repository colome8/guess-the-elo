from collections import Counter

import polars as pl
import pytest

from src.data.ingest import build_row, iter_candidates
from src.data.pgn import parse_movetext
from src.models.gru import GruNet
from src.models.sequence import SequenceModel
from src.truncation import truncate_evals, truncate_games, with_truncated_inputs

SMALL_NET = {"emb_dim": 8, "hidden": 16, "layers": 1, "dropout": 0.0, "head_hidden": 16}


@pytest.fixture
def games(sample_games):
    rows = [
        build_row(candidate, parse_movetext(candidate.game.movetext), "2026-09", 1.0)
        for candidate in iter_candidates(sample_games.values(), Counter())
    ]
    return pl.DataFrame(rows)


@pytest.fixture
def evals(games):
    """Distinct made-up evaluations per position, so a wrong cut would change the inputs."""
    return games.select(
        "game_id", evals_cp=pl.col("num_plies").map_elements(
            lambda n: [10 * (i % 7) - 30 for i in range(n + 1)], return_dtype=pl.List(pl.Int64)
        )
    )


def test_truncate_games_cuts_every_per_move_list(games):
    cut = truncate_games(games, 10)
    assert cut["num_plies"].to_list() == [min(n, 10) for n in games["num_plies"]]
    for name in ("moves_uci", "clocks"):
        assert (cut[name].list.len() == cut["num_plies"]).all()
        first = games[name].list.head(10).to_list()
        assert cut[name].to_list() == first  # the beginning is kept as it was


def test_truncate_evals_keeps_one_value_per_position(evals):
    cut = truncate_evals(evals, 10)
    assert (cut["evals_cp"].list.len() <= 11).all()
    assert cut["evals_cp"].to_list() == evals["evals_cp"].list.head(11).to_list()


def test_cut_model_reads_only_the_first_half_moves(games, evals):
    model = SequenceModel(GruNet, True, SMALL_NET, {"batch_size": 4, "max_epochs": 2},
                          evals_loader=lambda: evals).fit(games)
    full = model.predict(games)

    longest = int(games["num_plies"].max())
    same_model, same_games = with_truncated_inputs(model, games, evals, longest)
    assert same_model.predict(same_games).equals(full)  # cutting after the end changes nothing

    cut_model, cut_games = with_truncated_inputs(model, games, evals, 20)
    assert not cut_model.predict(cut_games).equals(full)
    assert model.evals_loader() is evals  # the original model is untouched


def test_lightgbm_features_are_recomputed_from_the_cut_games(games, evals):
    from src.features.build import build_part
    from src.models.lgbm import LgbmModel

    model = LgbmModel(["game", "opening", "clock", "engine"], {})
    cut_model, cut_games = with_truncated_inputs(model, games, evals, 20)
    features = cut_model.feature_loader(("base", "engine"))
    assert features.height == 2 * games.height
    assert (features["num_plies"] <= 20).all()
    expected = build_part(truncate_games(games, 20), "engine", truncate_evals(evals, 20))
    assert features.select(expected.columns).sort("game_id", "color").equals(
        expected.sort("game_id", "color")
    )
