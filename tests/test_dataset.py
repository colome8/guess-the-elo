from collections import Counter

import numpy as np
import polars as pl
import pytest

from src.data.ingest import build_row, iter_candidates
from src.data.pgn import parse_movetext
from src.features.clock import time_spent
from src.features.engine import move_losses
from src.models.dataset import (
    MAX_RELATIVE_TIME,
    PAD,
    UNKNOWN,
    build_vocabulary,
    encode_games,
    encode_plies,
    ply_features,
)


@pytest.fixture
def rapid_game(sample_games):
    """The real 600+5 fixture game, with flat engine evaluations (one per position)."""
    candidate = next(iter_candidates([sample_games["IfpLcmIp"]], Counter()))
    row = build_row(candidate, parse_movetext(candidate.game.movetext), "2026-09", 1.0)
    return row | {"engine_cp": [0] * (row["num_plies"] + 1)}


def column(name, use_engine=True):
    return ply_features(use_engine).index(name)


def test_vocabulary_reserves_padding_and_unknown():
    vocab = build_vocabulary([["e2e4", "e7e5"], ["e2e4", "g8f6"]], min_count=2)
    assert vocab == {"e2e4": 2}
    vocab = build_vocabulary([["e2e4", "e7e5"]])
    assert sorted(vocab.values()) == [2, 3] and PAD not in vocab.values()


def test_time_spent_matches_the_clock_features(rapid_game):
    plies = encode_plies(rapid_game, max_plies=500, use_engine=False)
    assert plies.shape == (rapid_game["num_plies"], len(ply_features(False)))
    for color in (0, 1):
        expected = time_spent(rapid_game["clocks"], 600, 5, color)
        got = plies[color::2, column("time_spent", False)] * 600
        np.testing.assert_allclose(got, expected, atol=1e-3)
    assert plies[0, column("time_spent", False)] == 0  # first moves are not timed
    assert set(plies[:, column("is_black", False)]) == {0.0, 1.0}


def test_engine_features_follow_the_move_losses(rapid_game):
    n = rapid_game["num_plies"]
    rapid_game["engine_cp"] = [0] * 11 + [-400] * (n + 1 - 11)  # White's move at ply 10 loses
    plies = encode_plies(rapid_game, max_plies=500, use_engine=True)
    drops = plies[:, column("win_chance_drop")]
    assert drops[10] > 0.3 and np.count_nonzero(drops) == 1
    assert drops[10] == pytest.approx(move_losses(rapid_game["engine_cp"], 0)[1][5])
    assert plies[11, column("win_chance_before")] > 0  # Black is now winning


def test_encode_games_pads_and_truncates(rapid_game):
    games = pl.DataFrame([rapid_game])
    vocab = {rapid_game["moves_uci"][0]: 2}
    encoded = encode_games(games, vocab, max_plies=30)
    assert encoded.moves.shape == (1, 30) and encoded.lengths[0] == 30  # truncated
    assert encoded.moves[0, 0] == 2 and encoded.moves[0, 1] == UNKNOWN
    np.testing.assert_array_equal(encoded.targets, games.select("white_elo", "black_elo"))

    long = encode_games(games, vocab, max_plies=500)
    n = rapid_game["num_plies"]
    assert long.lengths[0] == n
    assert (long.moves[0, n:] == PAD).all() and not long.plies[0, n:].any()


def test_inputs_do_not_depend_on_the_ratings(rapid_game):
    games = pl.DataFrame([rapid_game])
    shuffled = games.with_columns(white_elo=pl.lit(3000), black_elo=pl.lit(500))
    a, b = (encode_games(g, {}, use_engine=True) for g in (games, shuffled))
    for name in ("moves", "plies", "lengths", "context"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert not np.array_equal(a.targets, b.targets)


def test_relative_times_are_capped_without_base_time(rapid_game):
    game = rapid_game | {"base_seconds": 0}  # e.g. 0+5: the initial clock is ~0
    plies = encode_plies(game, max_plies=500, use_engine=False)
    times = plies[:, [column("time_spent", False), column("clock_left", False)]]
    assert times.max() == MAX_RELATIVE_TIME
