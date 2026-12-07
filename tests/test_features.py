import pytest

from src import config
from src.data.pgn import MATE_SCORE_CP, parse_movetext
from src.features.clock import berserked, player_clock_stats, time_spent
from src.features.engine import (
    evaluate_game,
    move_losses,
    open_engine,
    player_engine_stats,
    win_chances,
)


@pytest.fixture
def rapid_clocks(sample_games):
    """Clocks of a real 600+5 game."""
    return parse_movetext(sample_games["IfpLcmIp"].movetext).clocks


def test_time_spent_uses_previous_clock_and_increment(rapid_clocks):
    # White clocks: 600, 603, 601 ... -> spent: 0 (untimed first move), 600-603+5=2, 603-601+5=7
    assert time_spent(rapid_clocks, 600, 5, color=0)[:3] == [0.0, 2.0, 7.0]
    # Black clocks: 600, 604, 607 ... -> spent: 0, 1, 2
    assert time_spent(rapid_clocks, 600, 5, color=1)[:3] == [0.0, 1.0, 2.0]
    assert len(time_spent(rapid_clocks, 600, 5, color=0)) == 65


def test_berserk_detection():
    clocks = [300.0, 150.0, 299.0, 148.0]  # Black starts with half of 300 s
    assert not berserked(clocks, 300, color=0)
    assert berserked(clocks, 300, color=1)
    assert time_spent(clocks, 300, 2, color=1) == [0.0, 2.0]  # no increment when berserking


def test_player_clock_stats(rapid_clocks):
    stats = player_clock_stats(rapid_clocks, 600, 5, color=1)
    assert stats["berserk"] == 0.0
    assert stats["time_trouble"] == 0.0  # Black never went below 8 minutes
    assert 0 < stats["mean_move_time"] < 10
    assert stats["min_clock_fraction"] == pytest.approx(min(rapid_clocks[1::2]) / 600)


def test_player_clock_stats_time_trouble():
    clocks = [60.0, 60.0, 30.0, 59.0, 4.0, 58.0]
    assert player_clock_stats(clocks, 60, 0, color=0)["time_trouble"] == 1.0
    assert player_clock_stats(clocks, 60, 0, color=1)["time_trouble"] == 0.0


def test_win_chances():
    assert win_chances(0) == 0
    assert win_chances(10_000) == pytest.approx(1, abs=1e-6)
    assert win_chances(-300) == pytest.approx(-win_chances(300))


def test_move_losses_by_color():
    # start 20 -> White plays (30) -> Black blunders (400) -> White gives it back (-500)
    evals = [20, 30, 400, -500]
    white_cp, white_wc = move_losses(evals, color=0)
    black_cp, _ = move_losses(evals, color=1)
    assert white_cp == [0.0, 900.0]
    assert black_cp == [370.0]
    assert white_wc[1] > config.BLUNDER_THRESHOLD


def test_move_losses_clip_mate_scores():
    cp, _ = move_losses([0, -MATE_SCORE_CP], color=0)
    assert cp == [config.EVAL_CLIP_CP]


def test_player_engine_stats():
    stats = player_engine_stats([20, 30, 400, -500], color=0)
    assert stats["acpl"] == 450.0
    assert stats["blunders"] == 1.0
    assert stats["blunder_rate"] == 0.5


@pytest.mark.skipif(not config.STOCKFISH_PATH.exists(), reason="Stockfish not installed")
def test_evaluate_game_with_stockfish():
    engine = open_engine()
    try:
        # Fool's mate: the last position is checkmate, scored without the engine.
        evals = evaluate_game(engine, ["f2f3", "e7e5", "g2g4", "d8h4"], nodes=2_000)
    finally:
        engine.quit()
    assert len(evals) == 5
    assert evals[-1] == -MATE_SCORE_CP
    assert evals[3] < -500  # Black has mate in one
