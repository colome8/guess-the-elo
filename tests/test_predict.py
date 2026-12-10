import polars as pl
import pytest

from src import predict as predict_module
from src.features.build import build_part
from src.models.ensemble import EnsembleModel
from src.models.gru import GruNet
from src.models.lgbm import LgbmModel
from src.models.online import needs_engine
from src.models.sequence import SequenceModel
from src.predict import (
    InvalidGame,
    engine_evals,
    load_served_model,
    predict,
    predict_by_move,
    read_game,
    read_games,
    stockfish_available,
)

SMALL_GRU = {"emb_dim": 8, "hidden": 16, "layers": 1, "dropout": 0.0, "head_hidden": 16}
TINY_LGBM = {"num_leaves": 3, "min_data_in_leaf": 1, "min_data_in_bin": 1, "num_threads": 1}


@pytest.fixture
def games(sample_pgn_text):
    return read_games(sample_pgn_text).games


@pytest.fixture
def evals(games):
    """Made-up evaluations, one per position, varied so that cutting them matters."""
    return games.select(
        "game_id", evals_cp=pl.col("num_plies").map_elements(
            lambda n: [15 * (i % 9) - 60 for i in range(n + 1)], return_dtype=pl.List(pl.Int64)
        )
    )


@pytest.fixture
def ensemble(games, evals):
    """A tiny GRU + LightGBM ensemble trained on the fixture games (with their ratings)."""
    gru = SequenceModel(GruNet, True, SMALL_GRU, {"batch_size": 4, "max_epochs": 2},
                        evals_loader=lambda: evals).fit(games)
    features = build_part(games, "base").join(
        build_part(games, "engine", evals), on=["game_id", "color"])
    lgbm = LgbmModel(["game", "clock", "engine"], TINY_LGBM, num_boost_round=5,
                     feature_loader=lambda parts: features).fit(games)
    members = {"gru": gru, "lgbm": lgbm}
    val = games.with_columns(sample_prob=pl.lit(1.0))  # evaluate() weights by it
    return EnsembleModel(list(members), loader=members.__getitem__).fit(games, val=val)


def test_read_games_keeps_valid_games_and_explains_the_rest(sample_pgn_text):
    result = read_games(sample_pgn_text)
    assert result.games["game_id"].to_list() == ["c4CXLdRD", "IfpLcmIp", "Bd5Me3wz", "synSWISS"]
    reasons = {error.game_id: error.reason for error in result.rejected}
    assert reasons == {"hqS3vrjU": "too_short", "AkWpC9JJ": "bot", "synBOT01": "bot",
                       "synNOCLK": "no_clock", "synSHORT": "too_short"}
    assert all(str(error) for error in result.rejected)  # a readable message for the app


def one_game_pgn(sample_pgn_text, game_id="c4CXLdRD"):
    blocks = sample_pgn_text.split("[Event ")
    return "[Event " + next(b for b in blocks if game_id in b)


@pytest.mark.parametrize(("change", "reason"), [
    (lambda pgn: pgn.replace("[Termination", '[Variant "Chess960"]\n[Termination'), "variant"),
    (lambda pgn: pgn.replace('[TimeControl "300+3"]', '[TimeControl "-"]'), "no_time_control"),
    (lambda pgn: pgn.replace("1. d4", "1. d5", 1), "illegal"),
])
def test_read_game_rejects_games_the_models_cannot_rate(sample_pgn_text, change, reason):
    pgn = one_game_pgn(sample_pgn_text)
    assert read_game(pgn).height == 1
    with pytest.raises(InvalidGame) as error:
        read_game(change(pgn))
    assert error.value.reason == reason


def test_predictions_do_not_depend_on_the_ratings_in_the_pgn(games, evals, ensemble):
    with_ratings = predict(ensemble, games, evals)
    no_ratings = games.with_columns(white_elo=pl.lit(None, pl.Int64),
                                    black_elo=pl.lit(None, pl.Int64))
    assert predict(ensemble, no_ratings, evals).equals(with_ratings)
    other_ratings = games.with_columns(white_elo=pl.lit(3000), black_elo=pl.lit(100))
    assert predict(ensemble, other_ratings, evals).equals(with_ratings)
    assert with_ratings.height == 2 * games.height


def test_engine_models_refuse_to_predict_without_evaluations(games, ensemble):
    assert needs_engine(ensemble)
    with pytest.raises(ValueError):
        predict(ensemble, games, None)


def test_predict_by_move_ends_with_the_whole_game(games, evals, ensemble):
    game = games.filter(pl.col("game_id") == "Bd5Me3wz")  # 30 half-moves
    curve = predict_by_move(ensemble, game, evals)
    assert curve.columns == ["plies", "color", "pred", "q10", "q90"]
    assert curve.filter(pl.col("color") == 0)["plies"].to_list() == list(range(20, 31))
    whole = predict(ensemble, game, evals).sort("color")
    last = curve.filter(pl.col("plies") == 30).sort("color")
    assert last["pred"].to_list() == pytest.approx(whole["pred"].to_list())
    # The tiny LightGBM is nearly constant; the GRU shows that the estimate moves with the game.
    gru_curve = predict_by_move(ensemble.models_["gru"], game, evals)
    assert gru_curve["pred"].n_unique() > 2


def test_load_served_model_falls_back_without_stockfish(monkeypatch):
    monkeypatch.setattr(predict_module, "load_model", lambda name: f"model:{name}")
    assert load_served_model(use_engine=True) == ("ensemble_engine", "model:ensemble_engine")
    assert load_served_model(use_engine=False)[0] == "ensemble_no_engine"


@pytest.mark.skipif(not stockfish_available(), reason="Stockfish not installed")
def test_engine_evals_score_every_position(games):
    game = games.filter(pl.col("game_id") == "Bd5Me3wz")
    evals = engine_evals(game, nodes=200)
    assert evals["game_id"].to_list() == ["Bd5Me3wz"]
    assert len(evals["evals_cp"][0]) == game["num_plies"][0] + 1
