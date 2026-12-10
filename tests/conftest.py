import math
from pathlib import Path

import polars as pl
import pytest
import zstandard

from src.data.pgn import RawGame, iter_raw_games
from src.features.build import build_part
from src.models.ensemble import EnsembleModel
from src.models.gru import GruNet
from src.models.lgbm import LgbmModel
from src.models.sequence import SequenceModel
from src.predict import read_games

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def compress_in_frames(text: str, n_frames: int) -> bytes:
    """Compress text as independent zstd frames, like the Lichess database files."""
    raw = text.encode("utf-8")
    size = math.ceil(len(raw) / n_frames)
    compressor = zstandard.ZstdCompressor()
    return b"".join(compressor.compress(raw[i : i + size]) for i in range(0, len(raw), size))


@pytest.fixture
def sample_pgn_text() -> str:
    """Nine games: real Lichess games (anonymized) plus synthetic edge cases."""
    return (FIXTURES_DIR / "sample_games.pgn").read_text(encoding="utf-8")


@pytest.fixture
def sample_games(sample_pgn_text: str) -> dict[str, RawGame]:
    """Sample games indexed by their Lichess game id."""
    games = iter_raw_games(sample_pgn_text.splitlines())
    return {game.headers["Site"].rsplit("/", 1)[-1]: game for game in games}


# --- A tiny served-like model, trained on the fixture games ----------------------------------

SMALL_GRU = {"emb_dim": 8, "hidden": 16, "layers": 1, "dropout": 0.0, "head_hidden": 16}
TINY_LGBM = {"num_leaves": 3, "min_data_in_leaf": 1, "min_data_in_bin": 1, "num_threads": 1}


@pytest.fixture
def games(sample_pgn_text):
    return read_games(sample_pgn_text).games


@pytest.fixture
def evals(games):
    """Made-up evaluations, one per position, varied so that cutting them matters."""
    return games.select(
        "game_id", evals_cp=pl.col("num_plies").map_elements(
            lambda n: [15 * (i % 9) - 60 for i in range(n + 1)], return_dtype=pl.List(pl.Int64)
        )
    )


@pytest.fixture
def ensemble(games, evals):
    """A tiny GRU + LightGBM ensemble trained on the fixture games (with their ratings)."""
    gru = SequenceModel(GruNet, True, SMALL_GRU, {"batch_size": 4, "max_epochs": 2},
                        evals_loader=lambda: evals).fit(games)
    features = build_part(games, "base").join(
        build_part(games, "engine", evals), on=["game_id", "color"])
    lgbm = LgbmModel(["game", "clock", "engine"], TINY_LGBM, num_boost_round=5,
                     feature_loader=lambda parts: features).fit(games)
    members = {"gru": gru, "lgbm": lgbm}
    val = games.with_columns(sample_prob=pl.lit(1.0))  # evaluate() weights by it
    return EnsembleModel(list(members), loader=members.__getitem__).fit(games, val=val)
