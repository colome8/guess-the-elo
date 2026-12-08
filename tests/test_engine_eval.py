import polars as pl
import pytest

from src import config
from src.features.engine_eval import (
    chunk_path,
    evaluate_games,
    load_engine_evals,
    pending_chunks,
)

GAMES = pl.DataFrame(
    {
        "game_id": ["c", "a", "b"],
        "moves_uci": [["e2e4", "e7e5"], ["f2f3", "e7e5", "g2g4", "d8h4"], ["d2d4"]],
    }
)


def test_pending_chunks_skips_written_files(tmp_path):
    assert pending_chunks(GAMES, tmp_path, chunk_games=2) == [0, 1]
    chunk_path(tmp_path, 0).touch()
    assert pending_chunks(GAMES, tmp_path, chunk_games=2) == [1]


@pytest.mark.skipif(not config.STOCKFISH_PATH.exists(), reason="Stockfish not installed")
def test_evaluate_games_writes_one_file_per_chunk(tmp_path):
    evaluate_games(GAMES, tmp_path, chunk_games=2, processes=1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["part_0000.parquet", "part_0001.parquet"]
    evals = load_engine_evals(tmp_path).sort("game_id")
    assert evals["game_id"].to_list() == ["a", "b", "c"]  # chunks follow the sorted ids
    assert evals["evals_cp"].list.len().to_list() == [5, 2, 3]
    assert evals["evals_cp"][0][-1] == -10_000  # fool's mate
