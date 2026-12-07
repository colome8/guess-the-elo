"""Benchmark Stockfish node limits on a stratified subset of training games.

Every game is evaluated with each node limit in ``config.BENCHMARK_NODES``; a smaller
subset is also evaluated with ``config.BENCHMARK_REFERENCE_NODES`` (a slow, strong
analysis used as ground truth). The output lets us choose the cheapest node limit whose
features agree with the reference, and measure the cost per position.

Usage::

    python -m src.features.engine_benchmark
"""

from __future__ import annotations

import time
from multiprocessing import Pool

import polars as pl
from tqdm import tqdm

from src import config
from src.data.load import load_games
from src.features.engine import evaluate_game, open_engine

OUTPUT_PATH = config.INTERIM_DIR / "engine_benchmark.parquet"

_engine = None


def _init_worker() -> None:
    global _engine
    _engine = open_engine()


def _evaluate(task: tuple[str, list[str], int]) -> dict:
    game_id, moves, nodes = task
    start = time.perf_counter()
    evals = evaluate_game(_engine, moves, nodes)
    return {
        "game_id": game_id,
        "nodes": nodes,
        "evals_cp": evals,
        "seconds": time.perf_counter() - start,
    }


def select_games(games: pl.DataFrame) -> pl.DataFrame:
    """A fixed number of random games per stratum (speed x rating bucket)."""
    return (
        games.sample(fraction=1.0, shuffle=True, seed=config.SEED)
        .group_by("speed", "rating_bucket", maintain_order=True)
        .head(config.BENCHMARK_GAMES_PER_STRATUM)
        .sample(fraction=1.0, shuffle=True, seed=config.SEED)
    )


def main() -> None:
    games = select_games(load_games(config.TRAIN_VAL_MONTHS))
    reference_ids = set(games["game_id"].head(config.BENCHMARK_REFERENCE_GAMES))
    tasks = [
        (row["game_id"], row["moves_uci"], nodes)
        for row in games.select("game_id", "moves_uci").iter_rows(named=True)
        for nodes in config.BENCHMARK_NODES
    ]
    tasks += [
        (row["game_id"], row["moves_uci"], config.BENCHMARK_REFERENCE_NODES)
        for row in games.select("game_id", "moves_uci").iter_rows(named=True)
        if row["game_id"] in reference_ids
    ]
    # Run the slowest tasks first so the pool stays busy until the end.
    tasks.sort(key=lambda task: -task[2] * len(task[1]))

    with Pool(config.ENGINE_PROCESSES, initializer=_init_worker) as pool:
        results = list(tqdm(pool.imap_unordered(_evaluate, tasks), total=len(tasks)))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(results).write_parquet(OUTPUT_PATH)
    print(f"Saved {len(results)} evaluations of {games.height} games to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
