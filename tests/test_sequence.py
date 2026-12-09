import pickle
from collections import Counter

import polars as pl
import pytest
import torch

from src.data.ingest import build_row, iter_candidates
from src.data.pgn import parse_movetext
from src.models import sequence
from src.models.gru import GruNet
from src.models.sequence import SequenceModel, lr_factor, pinball_loss, pool_by_color
from src.models.transformer import TransformerNet

SMALL_NETS = {
    GruNet: {"emb_dim": 8, "hidden": 16, "layers": 1, "dropout": 0.0, "head_hidden": 16},
    TransformerNet: {"emb_dim": 8, "d_model": 16, "layers": 2, "heads": 2, "ff_dim": 32,
                     "dropout": 0.0, "head_hidden": 16, "max_positions": 12},
}


def alibi_transformer(**params):
    return TransformerNet(positions="alibi", **params)


SMALL_NETS[alibi_transformer] = SMALL_NETS[TransformerNet]
NETS = pytest.mark.parametrize("build_net", list(SMALL_NETS), ids=lambda n: n.__name__)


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


@NETS
def test_output_does_not_depend_on_padding(build_net):
    torch.manual_seed(0)
    net = build_net(vocab_size=10, n_ply_features=3, n_context=2, **SMALL_NETS[build_net]).eval()
    moves = torch.randint(2, 10, (2, 12))
    plies, context = torch.randn(2, 12, 3), torch.randn(2, 2)
    lengths = torch.tensor([12, 7])
    out = net(moves, plies, lengths, context)
    assert out.shape == (2, 2, 3)
    moves[1, 7:], plies[1, 7:] = 3, 99.0  # change only the padding of the second game
    torch.testing.assert_close(net(moves, plies, lengths, context), out)


DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


@NETS
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("use_engine", [True, False])
def test_sequence_model_fits_predicts_and_pickles(games, build_net, use_engine, device,
                                                  monkeypatch):
    monkeypatch.setattr(sequence, "default_device", lambda: torch.device(device))
    net_params = SMALL_NETS[build_net] | ({"max_positions": 160} if build_net is not GruNet
                                          else {})
    model = SequenceModel(
        build_net, use_engine, net_params,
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


@pytest.mark.parametrize("positions", ["learned", "alibi"])
def test_attention_ignores_padding_and_sums_to_one(positions):
    torch.manual_seed(0)
    net = TransformerNet(vocab_size=10, n_ply_features=3, n_context=2,
                         **SMALL_NETS[TransformerNet], positions=positions).eval()
    net.keep_attention = True
    lengths = torch.tensor([12, 7])
    net(torch.randint(2, 10, (2, 12)), torch.randn(2, 12, 3), lengths, torch.randn(2, 2))
    assert len(net.attention) == 2
    for weights in net.attention:  # (B, heads, L, L)
        assert weights.shape == (2, 2, 12, 12)
        torch.testing.assert_close(weights.sum(-1), torch.ones(2, 2, 12))
        assert (weights[1, :, :, 7:] == 0).all()  # nobody looks at the padding


@pytest.mark.parametrize("positions", ["learned", "alibi"])
def test_transformer_rejects_games_longer_than_its_positions(positions):
    net = TransformerNet(vocab_size=10, n_ply_features=3, n_context=2,
                         **SMALL_NETS[TransformerNet], positions=positions)
    with pytest.raises(IndexError):
        net(torch.randint(2, 10, (1, 13)), torch.randn(1, 13, 3), torch.tensor([13]),
            torch.randn(1, 2))


def test_lr_factor_warms_up_then_decays_to_zero():
    factors = [lr_factor(step, warmup_steps=4, total_steps=20) for step in range(20)]
    assert factors[:4] == [0.25, 0.5, 0.75, 1.0]  # linear warmup
    assert factors[4] == 1.0
    assert all(a >= b for a, b in zip(factors[3:], factors[4:], strict=False))  # then only down
    assert lr_factor(20, 4, 20) == pytest.approx(0.0)
    assert lr_factor(12, 4, 20) == pytest.approx(0.5)  # halfway through the decay


def test_cosine_schedule_reaches_the_end_of_training(games):
    model = SequenceModel(
        GruNet, False, SMALL_NETS[GruNet],
        {"batch_size": 4, "max_epochs": 3, "lr_schedule": "cosine", "learning_rate": 0.01},
    ).fit(games)
    rates = [row["learning_rate"] for row in model.history_]
    assert rates[0] > rates[1] > rates[2] == pytest.approx(0.0)


def test_alibi_bias_penalises_distance_and_blocks_padding():
    net = TransformerNet(vocab_size=10, n_ply_features=3, n_context=2,
                         **SMALL_NETS[TransformerNet], positions="alibi")
    slopes = net.alibi_slopes.tolist()
    assert slopes == [2.0 ** -4, 2.0 ** -8]  # 2 heads: 2^(-8h/H)
    padding = torch.tensor([[False] * 5, [False] * 3 + [True] * 2])
    bias = net.alibi_bias(padding).reshape(2, 2, 5, 5)  # (B, heads, L, L)
    assert bias[0, 0, 1, 3].item() == pytest.approx(-2 * slopes[0])
    assert bias[0, 1, 4, 0].item() == pytest.approx(-4 * slopes[1])
    assert (bias[0].diagonal(dim1=-2, dim2=-1) == 0).all()
    assert torch.isinf(bias[1, :, :, 3:]).all() and torch.isfinite(bias[1, :, :, :3]).all()


def test_old_transformers_without_positions_attribute_still_work():
    net = TransformerNet(vocab_size=10, n_ply_features=3, n_context=2,
                         **SMALL_NETS[TransformerNet]).eval()
    del net.positions  # as in a network pickled before the option existed
    out = net(torch.randint(2, 10, (1, 12)), torch.randn(1, 12, 3), torch.tensor([12]),
              torch.randn(1, 2))
    assert out.shape == (1, 2, 3)
