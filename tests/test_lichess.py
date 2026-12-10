import pytest
import requests

from src import config
from src.lichess import (
    GAME_EXPORT_PARAMS,
    LichessError,
    fetch_game_pgn,
    fetch_user_games_pgn,
    looks_like_pgn,
    parse_game_id,
    pgn_from_input,
)

PGN = '[Event "Rated blitz game"]\n[Result "1-0"]\n\n1. e4 { [%clk 0:03:00] } 1-0\n'


class FakeResponse:
    def __init__(self, status: int, text: str = "") -> None:
        self.status_code, self.text = status, text
        self.ok = 200 <= status < 300


class FakeSession:
    """Records the request and answers with a canned response (no network in tests)."""

    def __init__(self, response=None, error: Exception | None = None) -> None:
        self.response, self.error, self.calls = response, error, []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if self.error:
            raise self.error
        return self.response


@pytest.mark.parametrize(("text", "game_id"), [
    ("https://lichess.org/abcdEFGH", "abcdEFGH"),
    ("https://lichess.org/abcdEFGH/black#32", "abcdEFGH"),
    ("lichess.org/abcdEFGH1234", "abcdEFGH"),
    ("  abcdEFGH ", "abcdEFGH"),
    ("abcdEFGH1234", "abcdEFGH"),
    ("https://lichess.org/abcdEFGH9", None),  # 9 characters: not a game id
    ("hello world", None),
    ("https://lichess.org/@/someone", None),
])
def test_parse_game_id(text, game_id):
    assert parse_game_id(text) == game_id


def test_looks_like_pgn():
    assert looks_like_pgn(PGN)
    assert looks_like_pgn("1. e4 e5 2. Nf3")
    assert not looks_like_pgn("https://lichess.org/abcdEFGH")


def test_fetch_sends_user_agent_and_never_asks_for_lichess_evals():
    session = FakeSession(FakeResponse(200, PGN))
    assert fetch_game_pgn("abcdEFGH", session) == PGN
    [(url, kwargs)] = session.calls
    assert url == f"{config.LICHESS_API_URL}/game/export/abcdEFGH"
    assert kwargs["headers"]["User-Agent"] == config.LICHESS_USER_AGENT
    assert kwargs["params"] == GAME_EXPORT_PARAMS and kwargs["params"]["evals"] == "false"
    assert kwargs["params"]["clocks"] == "true"
    assert kwargs["timeout"] == config.LICHESS_TIMEOUT_SECONDS


@pytest.mark.parametrize(("session", "reason"), [
    (FakeSession(FakeResponse(429)), "rate_limited"),
    (FakeSession(FakeResponse(404)), "not_found"),
    (FakeSession(FakeResponse(500)), "unavailable"),
    (FakeSession(error=requests.ConnectionError()), "unavailable"),
    (FakeSession(FakeResponse(200, PGN.replace('"1-0"', '"*"'))), "ongoing"),
])
def test_fetch_errors(session, reason):
    with pytest.raises(LichessError) as error:
        fetch_game_pgn("abcdEFGH", session)
    assert error.value.reason == reason
    assert len(session.calls) == 1  # no retry loop, even on 429


def test_pgn_from_input():
    session = FakeSession(FakeResponse(200, PGN))
    assert pgn_from_input(PGN, session) == PGN and not session.calls  # pasted PGN: no request
    assert pgn_from_input("https://lichess.org/abcdEFGH", session) == PGN
    with pytest.raises(LichessError, match="Paste a Lichess game link"):
        pgn_from_input("not a game", session)


def test_fetch_user_games_asks_for_clocks_and_rated_blitz_rapid():
    session = FakeSession(FakeResponse(200, PGN + "\n" + PGN))
    assert fetch_user_games_pgn(" @Some_User-1 ", 500, session).count("[Event") == 2
    [(url, kwargs)] = session.calls
    assert url == f"{config.LICHESS_API_URL}/api/games/user/Some_User-1"
    params = kwargs["params"]
    assert params["max"] == config.USER_GAMES_MAX  # capped
    assert params["clocks"] == "true" and params["evals"] == "false"
    assert params["rated"] == "true" and params["perfType"] == "blitz,rapid"
    assert kwargs["headers"]["User-Agent"] == config.LICHESS_USER_AGENT


@pytest.mark.parametrize(("username", "session", "reason"), [
    ("a", FakeSession(FakeResponse(200, PGN)), "bad_username"),
    ("bad name", FakeSession(FakeResponse(200, PGN)), "bad_username"),
    ("../game", FakeSession(FakeResponse(200, PGN)), "bad_username"),
    ("nobody", FakeSession(FakeResponse(404)), "user_not_found"),
    ("busy", FakeSession(FakeResponse(429)), "rate_limited"),
])
def test_fetch_user_games_errors(username, session, reason):
    with pytest.raises(LichessError) as error:
        fetch_user_games_pgn(username, 10, session)
    assert error.value.reason == reason
