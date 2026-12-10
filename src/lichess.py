"""Download games from the Lichess API.

Follows the API rules (lichess-org/api OpenAPI spec): a ``User-Agent`` naming the app, one
request at a time, and no retry loop on HTTP 429 (the caller is told to wait a minute).
Lichess's own ``[%eval]`` comments are never requested: the models use our Stockfish
evaluations only (whether Lichess has an analysis depends on the rating, see config).
"""

from __future__ import annotations

import re
import threading

import requests

from src import config

GAME_EXPORT_PARAMS = {
    "clocks": "true",  # [%clk] comments, a model input
    "evals": "false",  # never Lichess's analysis
    "opening": "true",
    "literate": "false",
}

ERROR_MESSAGES = {
    "bad_username": "Lichess usernames have 2 to 30 letters, digits, '_' or '-'.",
    "user_not_found": "Lichess has no user with that name.",
    "bad_input": "Paste a Lichess game link, a game id (8 characters) or the PGN of a game.",
    "not_found": "Lichess has no game with that id.",
    "ongoing": "The game is still being played; try again when it has finished.",
    "rate_limited": "Lichess asked us to slow down (HTTP 429). Please try again in a minute.",
    "unavailable": "Could not reach Lichess right now. Please try again later.",
}

# A game URL is lichess.org/<8-char id>, optionally followed by the 4-char player id
# (lichess.org/<12 chars>) or by /white, /black.
_URL_ID = re.compile(r"lichess\.org/([A-Za-z0-9]{8})(?:[A-Za-z0-9]{4})?(?![A-Za-z0-9])")
_BARE_ID = re.compile(r"([A-Za-z0-9]{8})(?:[A-Za-z0-9]{4})?")
_USERNAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{1,29}")
_one_request_at_a_time = threading.Lock()


class LichessError(RuntimeError):
    def __init__(self, reason: str) -> None:
        super().__init__(ERROR_MESSAGES[reason])
        self.reason = reason


def looks_like_pgn(text: str) -> bool:
    return "[Event " in text or re.search(r"(^|\s)1\.\s*\S", text) is not None


def parse_game_id(text: str) -> str | None:
    """The 8-character game id of a Lichess URL or bare id, or ``None``."""
    text = text.strip()
    match = _URL_ID.search(text) or _BARE_ID.fullmatch(text)
    return match.group(1) if match else None


def _get_pgn(
    path: str, params: dict, not_found: str, session: requests.Session | None
) -> str:
    session = session or requests.Session()
    try:
        with _one_request_at_a_time:
            response = session.get(
                f"{config.LICHESS_API_URL}{path}",
                params=params,
                headers={"User-Agent": config.LICHESS_USER_AGENT,
                         "Accept": "application/x-chess-pgn"},
                timeout=config.LICHESS_TIMEOUT_SECONDS,
            )
    except requests.RequestException as error:
        raise LichessError("unavailable") from error
    if response.status_code == 429:
        raise LichessError("rate_limited")
    if response.status_code == 404:
        raise LichessError(not_found)
    if not response.ok:
        raise LichessError("unavailable")
    return response.text


def fetch_game_pgn(game_id: str, session: requests.Session | None = None) -> str:
    """The PGN of one finished game, with clocks and the opening name."""
    pgn = _get_pgn(f"/game/export/{game_id}", GAME_EXPORT_PARAMS, "not_found", session)
    if '[Result "*"]' in pgn:
        raise LichessError("ongoing")
    return pgn


def pgn_from_input(text: str, session: requests.Session | None = None) -> str:
    """What the user pasted, as PGN: kept as is if it is PGN, downloaded if it is a link/id."""
    if looks_like_pgn(text):
        return text
    game_id = parse_game_id(text)
    if game_id is None:
        raise LichessError("bad_input")
    return fetch_game_pgn(game_id, session)


def user_games_params(max_games: int) -> dict:
    """The user's latest finished rated blitz and rapid games, newest first, with clocks.

    Clocks and the opening are off by default on this endpoint, so they are asked for.
    """
    return {
        "max": max_games,
        "rated": "true",
        "perfType": ",".join(config.ALLOWED_SPEEDS),
        "finished": "true",
        "sort": "dateDesc",
        **GAME_EXPORT_PARAMS,
    }


def fetch_user_games_pgn(
    username: str, max_games: int = config.USER_GAMES_DEFAULT,
    session: requests.Session | None = None,
) -> str:
    """The PGN of a user's latest rated blitz and rapid games (several games, one text)."""
    username = username.strip().lstrip("@")
    if not _USERNAME.fullmatch(username):
        raise LichessError("bad_username")
    max_games = max(1, min(max_games, config.USER_GAMES_MAX))
    return _get_pgn(f"/api/games/user/{username}", user_games_params(max_games),
                    "user_not_found", session)
