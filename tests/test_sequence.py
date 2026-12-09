import pickle
from collections import Counter

import polars as pl
import pytest
import torch

from src.data.ingest import build_row, iter_candidates
from src.data.pgn import parse_movetext
from src.models import sequence
from src.models.gru import GruNet
from src.models.sequence import SequenceModel, pinball_loss, pool_by_color

SMALL_NET = {"emb_dim": 8, "hidden": 16, "layers": 1, "dropout": 0.0, "head_hidden": 16}


@pytest.fixture
def games(sample_games):
    """The fixture games that pass the filters, as rows of the processed table."""
    rows = [
        build_row(candidate, parse_movetext(candidate.game.movetext), "2026-09", 1.0)
        for candidate in iter_candidates(sample_games.values(), Counter())
    ]
    return pl.DataFrame(rows)


def flat_evals(games):
    """Engine evaluations of 0 for every position, in the format of the engine table."""
    return lambda: games.select(
        "game_id", evals_cp=pl.col("num_plies").map_elements(
            lambda n: [0] * (n + 1), return_dtype=pl.List(pl.Int64)
        )
    )


def test_pinball_loss_by_hand():
    quantiles = torch.tensor([0.1, 0.5, 0.9])
    pred = torch.zeros(1, 2, 3)
    # True value 1 above every prediction: under-predicting costs q * 1.
    assert pinball_loss(pred, torch.ones(1, 2), quantiles).item() == pytest.approx(0.5)
    # True value 1 below the 0.9 quantile: over-predicting costs only (1 - 0.9) * 1.
    loss = pinball_loss(pred[..., 2:], -torch.ones(1, 2), quantiles[2:])
    assert loss.item() == pytest.approx(0.1)


def test_pooling_ignores_padding_and_splits_colors():
    states = torch.arange(6, dtype=torch.float32).reshape(1, 6, 1)  # 0..5
    pooled = pool_by_color(states, torch.tensor([4]))  # positions 4 and 5 are padding
    assert pooled[0, 0].tolist() == [1.0, 2.0]  # White: positions 0, 2 -> mean 1, max 2
    assert pooled[0, 1].tolist() == [2.0, 3.0]  # Black: positions 1, 3 -> mean 2, max 3


def test_gru_output_does_not_depend_on_padding():
    torch.manual_seed(0)
    net = GruNet(vocab_size=10, n_ply_features=3, n_context=2, **SMALL_NET).eval()
    moves = torch.randint(2, 10, (2, 12))
    plies, context = torch.randn(2, 12, 3), torch.randn(2, 2)
    lengths = torch.tensor([12, 7])
    out = net(moves, plies, lengths, context)
    assert out.shape == (2, 2, 3)
    moves[1, 7:], plies[1, 7:] = 3, 99.0  # change only the padding of the second game
    torch.testing.assert_close(net(moves, plies, lengths, context), out)


DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("use_engine", [True, False])
def test_sequence_model_fits_predicts_and_pickles(games, use_engine, device, monkeypatch):
    monkeypatch.setattr(sequence, "default_device", lambda: torch.device(device))
    model = SequenceModel(
        GruNet, use_engine, SMALL_NET,
        {"batch_size": 4, "max_epochs": 25, "patience": 100, "learning_rate": 0.01},
        evals_loader=flat_evals(games),
    ).fit(games, val=games)
    losses = [row["train_loss"] for row in model.history_]
    assert losses[-1] < losses[0] / 2  # it can learn a handful of games
    pred = model.predict(games)
    assert pred.height == 2 * games.height and set(pred["color"]) == {0, 1}
    assert (pred["q10"] <= pred["pred"]).all() and (pred["pred"] <= pred["q90"]).all()

    assert model.predict_encoded(model.encode(games)).equals(pred)

    restored = pickle.loads(pickle.dumps(model))
    restored.evals_loader = flat_evals(games)
    assert restored.predict(games).equals(pred)
