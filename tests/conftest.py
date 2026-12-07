from pathlib import Path

import pytest

from src.data.pgn import RawGame, iter_raw_games

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_pgn_text() -> str:
    """Nine games: real Lichess games (anonymized) plus synthetic edge cases."""
    return (FIXTURES_DIR / "sample_games.pgn").read_text(encoding="utf-8")


@pytest.fixture
def sample_games(sample_pgn_text: str) -> dict[str, RawGame]:
    """Sample games indexed by their Lichess game id."""
    games = iter_raw_games(sample_pgn_text.splitlines())
    return {game.headers["Site"].rsplit("/", 1)[-1]: game for game in games}
