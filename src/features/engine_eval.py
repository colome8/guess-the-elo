"""Evaluate every position of the train, validation and test games with Stockfish.

Games are processed in fixed chunks (sorted by game id) and each chunk is written to its own
Parquet file as soon as it is done, so an interrupted run resumes where it stopped. One
single-threaded engine runs per process, with ``config.ENGINE_NODES`` nodes per position.

Usage::

    python -m src.features.engine_eval --limit 200   # smoke test
    python -m src.features.engine_eval               # all games of the train/val/test splits
"""

from __future__ import annotations

import argparse
import logging
import time
from multiprocessing import Pool
from pathlib import Path

import polars as pl
from tqdm import tqdm

from src import config
from src.data.split import SPLITS, load_split
from src.features.engine import evaluate_game, open_engine

OUTPUT_DIR = config.INTERIM_DIR / "engine"
CHUNK_GAMES = 2_000

logger = logging.getLogger(__name__)
_engine = None


def _init_worker() -> None:
    global _engine
    _engine = open_engine()


def _evaluate(task: tuple[str, list[str]]) -> dict:
    game_id, moves = task
    return {
        "game_id": game_id,
        "nodes": config.ENGINE_NODES,
        "evals_cp": evaluate_game(_engine, moves, config.ENGINE_NODES),
    }


def chunk_path(out_dir: Path, index: int) -> Path:
    return out_dir / f"part_{index:04d}.parquet"


def pending_chunks(games: pl.DataFrame, out_dir: Path, chunk_games: int) -> list[int]:
    """Indices of the chunks that have not been written yet."""
    n_chunks = -(-games.height // chunk_games)
    return [i for i in range(n_chunks) if not chunk_path(out_dir, i).exists()]


def evaluate_games(
    games: pl.DataFrame,
    out_dir: Path,
    chunk_games: int = CHUNK_GAMES,
    processes: int = config.ENGINE_PROCESSES,
) -> None:
    """Evaluate ``games`` (``game_id``, ``moves_uci``) chunk by chunk into ``out_dir``."""
    games = games.select("game_id", "moves_uci").sort("game_id")
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = pending_chunks(games, out_dir, chunk_games)
    logger.info("%d games, %d chunks pending in %s", games.height, len(todo), out_dir)
    with Pool(processes, initializer=_init_worker) as pool:
        for index in tqdm(todo, desc="chunks"):
            chunk = games.slice(index * chunk_games, chunk_games)
            start = time.perf_counter()
            rows = list(pool.imap_unordered(_evaluate, chunk.iter_rows(), chunksize=4))
            path = chunk_path(out_dir, index)
            tmp = path.with_suffix(".tmp")
            pl.DataFrame(rows).sort("game_id").write_parquet(tmp)
            tmp.replace(path)
            logger.info(
                "chunk %d: %d games in %.0f s", index, len(rows), time.perf_counter() - start
            )


def load_engine_evals(out_dir: Path = OUTPUT_DIR) -> pl.DataFrame:
    """All evaluations written so far: ``game_id, nodes, evals_cp``."""
    return pl.read_parquet(out_dir / "part_*.parquet")


ENGINE_COLUMN = "engine_cp"


def attach_engine_evals(games: pl.DataFrame, evals: pl.DataFrame) -> pl.DataFrame:
    """``games`` with our engine evaluations in ``engine_cp`` (inner join on ``game_id``).

    They have one value per position (``num_plies + 1``) for every game. The name differs
    on purpose from Lichess' own ``evals_cp``, a forbidden input: whether Lichess analysed
    a game depends on the players' rating.
    """
    return games.join(
        evals.select("game_id", pl.col("evals_cp").alias(ENGINE_COLUMN)), on="game_id"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--limit", type=int, help="evaluate only the first N games")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    games = pl.concat([load_split(split).select("game_id", "moves_uci") for split in SPLITS])
    out_dir = args.out
    if args.limit:
        games = games.sort("game_id").head(args.limit)
        out_dir = out_dir.with_name(f"{out_dir.name}_limit{args.limit}")
    evaluate_games(games, out_dir)
    evals = load_engine_evals(out_dir)
    logger.info("Done: %d games evaluated in %s", evals.height, out_dir)


if __name__ == "__main__":
    main()
