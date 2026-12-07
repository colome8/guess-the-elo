import pytest

from src.data.pgn import (
    MATE_SCORE_CP,
    iter_raw_games,
    parse_clock,
    parse_eval,
    parse_header_line,
    parse_movetext,
)


def test_parse_header_line():
    assert parse_header_line('[WhiteElo "1500"]') == ("WhiteElo", "1500")
    assert parse_header_line('[Opening "King\'s Pawn Game"]') == ("Opening", "King's Pawn Game")
    assert parse_header_line("1. e4 e5") is None


def test_iter_raw_games_reads_all_games(sample_games):
    assert len(sample_games) == 9
    game = sample_games["IfpLcmIp"]
    assert game.headers["WhiteElo"] == "951"
    assert game.headers["TimeControl"] == "600+5"
    assert game.movetext.startswith("1. e4 { [%clk 0:10:00] }")
    assert game.movetext.endswith("0-1")


def test_iter_raw_games_skips_partial_first_game_and_drops_last(sample_pgn_text):
    # Simulate a window that starts in the middle of a game and ends in the middle of another.
    lines = sample_pgn_text.splitlines()
    cut_start = lines[18:]  # line 18 is the movetext of the first game
    cut_both = cut_start[:-1]
    complete = list(iter_raw_games(cut_start))
    windowed = list(iter_raw_games(cut_both, drop_last=True))
    assert complete[0].headers["Site"].endswith("IfpLcmIp")
    assert len(windowed) == len(complete) - 1


def test_parse_clock():
    assert parse_clock("0:05:00") == 300
    assert parse_clock("1:00:01") == 3601
    assert parse_clock("0:00:05.3") == pytest.approx(5.3)


def test_parse_eval():
    assert parse_eval("0.15") == 15
    assert parse_eval("-1.2") == -120
    assert parse_eval("#3") == MATE_SCORE_CP
    assert parse_eval("#-2") == -MATE_SCORE_CP


def test_parse_movetext_with_eval_and_nags(sample_games):
    moves = parse_movetext(sample_games["c4CXLdRD"].movetext)
    assert len(moves.uci) == len(moves.clocks) == len(moves.evals) == 89
    assert moves.uci[:3] == ["d2d4", "e7e5", "d4d5"]  # "e5?!" and "d5?" annotations ignored
    assert moves.clocks[:2] == [300, 300]
    assert moves.evals[:3] == [15, 113, 0]
    assert moves.uci[-1] == "d7d8q"  # promotion
    assert moves.evals[-1] == MATE_SCORE_CP  # "#8"


def test_parse_movetext_without_eval(sample_games):
    moves = parse_movetext(sample_games["IfpLcmIp"].movetext)
    assert len(moves.uci) == 130
    assert "f2f1q" in moves.uci  # black promotion
    assert "e8g8" in moves.uci  # black castles short
    assert all(e is None for e in moves.evals)
    assert all(c is not None for c in moves.clocks)


def test_parse_movetext_without_clock(sample_games):
    moves = parse_movetext(sample_games["synNOCLK"].movetext)
    assert len(moves.uci) == 130
    assert all(c is None for c in moves.clocks)


def test_parse_movetext_ignores_text_comments():
    movetext = "1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } { Black wins. } 0-1"
    moves = parse_movetext(movetext)
    assert moves.uci == ["e2e4", "e7e5"]
    assert moves.clocks == [180, 180]


def test_parse_movetext_rejects_illegal_move():
    with pytest.raises(ValueError):
        parse_movetext("1. e4 e5 2. Ke3 Ke6 3. Qh8 1-0")
