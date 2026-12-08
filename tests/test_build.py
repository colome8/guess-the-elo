import math
from collections import Counter

import chess
import polars as pl
import pytest

from src import config
from src.data.ingest import build_row, iter_candidates
from src.data.pgn import parse_movetext
from src.features import board
from src.features.build import (
    FEATURE_GROUPS,
    build_part,
    feature_columns,
    game_rows,
    player_engine_features,
    player_score,
)
from src.models.inputs import check_inputs


@pytest.fixture
def rapid_game(sample_games):
    """The real 600+5 fixture game as a row of the processed table."""
    candidate = next(iter_candidates([sample_games["IfpLcmIp"]], Counter()))
    moves = parse_movetext(candidate.game.movetext)
    return build_row(candidate, moves, "2026-09", 1.0)


def test_majors_and_minors():
    assert board.majors_and_minors(chess.Board()) == 14
    assert board.majors_and_minors(chess.Board("4k3/8/8/8/8/8/4P3/R3K3 w - - 0 1")) == 1


def test_move_phases_start_with_the_opening(rapid_game):
    phases = board.move_phases(rapid_game["moves_uci"])
    assert len(phases) == rapid_game["num_plies"]
    assert set(phases[: board.OPENING_PLIES]) == {"opening"}
    assert "middlegame" in phases


def test_move_phases_endgame_rule(monkeypatch, rapid_game):
    monkeypatch.setattr(board, "ENDGAME_MAX_PIECES", 14)  # every position counts as endgame
    assert set(board.move_phases(rapid_game["moves_uci"])) == {"endgame"}


def test_rows_mirror_the_opponent(rapid_game):
    n = rapid_game["num_plies"]
    evals = [0] * 11 + [-400] * (n + 1 - 11)  # White's 6th move (ply 10) loses 4 pawns for good
    white, black = game_rows(rapid_game, evals, part="engine")
    assert (white["color"], black["color"]) == (0, 1)
    assert white["acpl"] > 0 and black["acpl"] == 0
    assert white["acpl"] == black["opp_acpl"] and black["acpl"] == white["opp_acpl"]


def test_build_part_uses_our_engine_evals(rapid_game):
    # Processed games have Lichess' own ``evals_cp`` (often missing, and forbidden as input);
    # the engine features must use ours, attached as ``engine_cp``.
    n = rapid_game["num_plies"]
    games = pl.DataFrame([rapid_game | {"evals_cp": None}])
    evals = pl.DataFrame({"game_id": [rapid_game["game_id"]], "evals_cp": [[0] * (n + 1)]})
    table = build_part(games, "engine", evals)
    assert table["acpl"].to_list() == [0.0, 0.0]


def test_base_rows_have_game_and_clock_features(rapid_game):
    white, black = game_rows(rapid_game, part="base")
    assert white["speed"] == "rapid" and white["eco"] == rapid_game["eco"]
    assert white["move_time"] == black["opp_move_time"]
    assert 0 < white["move_time"] < 1  # relative to the 600 s initial clock
    assert math.isnan(white["move_time_endgame"]) or white["move_time_endgame"] >= 0
    assert {white["score"], black["score"]} <= {0.0, 0.5, 1.0}


def test_blunders_are_split_by_clock():
    # White's clock after each move: 60, 4, 3 -> the 3rd move is played with 4 s left.
    game = {"clocks": [60.0, 60.0, 4.0, 59.0, 3.0, 58.0], "base_seconds": 60,
            "increment_seconds": 0}
    phases = ["opening"] * 6
    evals = [0, 0, 0, 0, 0, -800, -800]  # White's 3rd move (ply 4) is a blunder
    features = player_engine_features(game, 0, phases, evals)
    assert features["blunder_rate"] == pytest.approx(1 / 3)
    assert features["blunder_rate_low_clock"] == 1.0
    assert features["blunder_rate_with_time"] == 0.0


def test_player_score():
    assert player_score("1-0", 0) == 1 and player_score("1-0", 1) == 0
    assert player_score("1/2-1/2", 1) == 0.5
    assert player_score("*", 0) is None


def test_feature_groups_are_leak_free():
    check_inputs(feature_columns([g for g in FEATURE_GROUPS if g != "outcome"]))
    with pytest.raises(ValueError, match="allow_outcome"):
        check_inputs(feature_columns(["outcome"]))
    assert not set(feature_columns(list(FEATURE_GROUPS))) & set(config.FORBIDDEN_COLUMNS)
