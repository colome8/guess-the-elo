import pytest

from src.data.filters import (
    header_reject_reason,
    movetext_reject_reason,
    parse_time_control,
    speed_category,
)


@pytest.mark.parametrize(
    ("time_control", "expected"),
    [("300+3", (300, 3)), ("60+0", (60, 0)), ("-", None), ("", None), ("abc+1", None)],
)
def test_parse_time_control(time_control, expected):
    assert parse_time_control(time_control) == expected


@pytest.mark.parametrize(
    ("base", "increment", "expected"),
    [
        (15, 0, "ultrabullet"),
        (60, 0, "bullet"),
        (120, 1, "bullet"),  # 160 s estimated
        (180, 0, "blitz"),
        (180, 2, "blitz"),  # 260 s
        (300, 3, "blitz"),  # 420 s
        (420, 3, "rapid"),  # 540 s
        (600, 5, "rapid"),  # 800 s
        (900, 10, "rapid"),  # 1300 s
        (1800, 0, "classical"),
    ],
)
def test_speed_category_matches_lichess(base, increment, expected):
    assert speed_category(base, increment) == expected


@pytest.mark.parametrize(
    ("game_id", "expected"),
    [
        ("c4CXLdRD", None),  # valid blitz game with engine evals
        ("IfpLcmIp", None),  # valid rapid game
        ("synSWISS", None),  # swiss events have no "Rated" prefix but are rated
        ("hqS3vrjU", "termination"),  # abandoned
        ("AkWpC9JJ", "speed"),  # bullet
        ("Bd5Me3wz", "provisional"),  # new players: 1500 +-246
        ("synBOT01", "bot"),
    ],
)
def test_header_reject_reason(sample_games, game_id, expected):
    assert header_reject_reason(sample_games[game_id].headers) == expected


def test_header_reject_reason_missing_values(sample_games):
    headers = dict(sample_games["IfpLcmIp"].headers)
    assert header_reject_reason({**headers, "WhiteElo": "?"}) == "missing_rating"
    without_diff = {k: v for k, v in headers.items() if k != "BlackRatingDiff"}
    assert header_reject_reason(without_diff) == "missing_rating_diff"
    assert header_reject_reason({**headers, "WhiteElo": "300", "BlackElo": "400"}) == (
        "rating_out_of_range"
    )


def test_movetext_reject_reason(sample_games):
    assert movetext_reject_reason(sample_games["synNOCLK"].movetext) == "no_clock"
    assert movetext_reject_reason(sample_games["synSHORT"].movetext) == "too_short"  # 7 plies
    assert movetext_reject_reason(sample_games["IfpLcmIp"].movetext) is None
