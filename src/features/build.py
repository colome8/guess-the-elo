"""Per-player feature table for the tree models.

One row per player and game (``game_id``, ``color``). Each row has

* game-level information (time control, length, opening, the player's colour);
* the player's own clock and engine features;
* the same features of the opponent, prefixed with ``opp_``: both ratings are strongly
  related, so how well the opponent played says a lot about the player too;
* optionally, the outcome of the game from the player's point of view (``score``,
  ``termination``), used only in the experiment that measures its value.

Times are relative to the initial clock, so that blitz and rapid are comparable. Features
that cannot be computed (e.g. no endgame was reached) are ``NaN``, which LightGBM handles
natively.

Usage::

    python -m src.features.build --part base     # no engine needed
    python -m src.features.build --part engine   # after src.features.engine_eval
"""

from __future__ import annotations

import argparse
import math
import statistics
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path

import polars as pl
from tqdm import tqdm

from src import config
from src.data.split import SPLITS, load_split
from src.features.board import PHASES, move_phases
from src.features.clock import (
    TIME_TROUBLE_FRACTION,
    berserked,
    player_clock_stats,
    player_clocks,
    time_spent,
)
from src.features.engine import move_losses

FEATURES_DIR = config.INTERIM_DIR / "features"
KEYS = ["game_id", "color"]

GAME_FEATURES = ["speed", "base_seconds", "increment_seconds", "num_plies", "color"]
OPENING_FEATURES = ["eco"]
CLOCK_FEATURES = [
    "move_time",
    "move_time_std",
    "opening_time",
    "clock_used",
    "min_clock",
    "time_trouble",
    "berserk",
    *[f"move_time_{phase}" for phase in PHASES],
]
ENGINE_FEATURES = [
    "acpl",
    "mean_wc_drop",
    "good_move_rate",
    "inaccuracy_rate",
    "mistake_rate",
    "blunder_rate",
    *[f"acpl_{phase}" for phase in PHASES],
    "blunder_rate_low_clock",
    "blunder_rate_with_time",
]
OUTCOME_FEATURES = ["score", "termination"]
CATEGORICAL_FEATURES = ["speed", "eco", "termination"]


def _with_opponent(names: list[str]) -> list[str]:
    return [*names, *[f"opp_{name}" for name in names]]


FEATURE_GROUPS = {
    "game": GAME_FEATURES,
    "opening": OPENING_FEATURES,
    "clock": _with_opponent(CLOCK_FEATURES),
    "engine": _with_opponent(ENGINE_FEATURES),
    "outcome": OUTCOME_FEATURES,
}
PARTS = {"base": ["game", "opening", "clock", "outcome"], "engine": ["engine"]}
# A column that every row of a part has; if it is null after a join, the part is missing.
PART_SENTINELS = {"base": "num_plies", "engine": "acpl"}


def feature_columns(groups: Sequence[str]) -> list[str]:
    """Model input columns of the given feature groups, in a fixed order."""
    return [column for group in groups for column in FEATURE_GROUPS[group]]


def _mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else math.nan


def _initial_clock(clocks: Sequence[float | None], base_seconds: int, color: int) -> float:
    berserk = berserked(clocks, base_seconds, color)
    return max(base_seconds / 2 if berserk else float(base_seconds), 1.0)


def _clock_before_moves(clocks: Sequence[float | None], initial: float, color: int) -> list[float]:
    """Clock of the player right before each of their moves."""
    return [initial, *player_clocks(clocks, color)[:-1]]


def player_clock_features(game: Mapping, color: int, phases: Sequence[str]) -> dict[str, float]:
    """Clock usage of one player, relative to their initial clock."""
    clocks, base, increment = game["clocks"], game["base_seconds"], game["increment_seconds"]
    stats = player_clock_stats(clocks, base, increment, color)
    initial = _initial_clock(clocks, base, color)
    spent = time_spent(clocks, base, increment, color)
    own_phases = phases[color::2]
    by_phase = {
        f"move_time_{phase}": _mean(
            [s / initial for k, (s, p) in enumerate(zip(spent, own_phases, strict=False))
             if k > 0 and p == phase]  # the first move is not timed
        )
        for phase in PHASES
    }
    return {
        "move_time": stats["mean_move_time"] / initial,
        "move_time_std": stats["std_move_time"] / initial,
        "opening_time": stats["opening_time"] / initial,
        "clock_used": stats["clock_used_fraction"],
        "min_clock": stats["min_clock_fraction"],
        "time_trouble": stats["time_trouble"],
        "berserk": stats["berserk"],
        **by_phase,
    }


def player_engine_features(
    game: Mapping, color: int, phases: Sequence[str], evals: Sequence[int]
) -> dict[str, float]:
    """Move quality of one player according to the engine."""
    cp_losses, wc_drops = move_losses(evals, color)
    n_moves = max(len(cp_losses), 1)
    own_phases = phases[color::2]
    initial = _initial_clock(game["clocks"], game["base_seconds"], color)
    clock_before = _clock_before_moves(game["clocks"], initial, color)
    low_clock = [c < TIME_TROUBLE_FRACTION * initial for c in clock_before]
    blunder = [d >= config.BLUNDER_THRESHOLD for d in wc_drops]
    moves = list(zip(blunder, low_clock, strict=False))

    def rate(condition: float) -> float:
        return sum(d >= condition for d in wc_drops) / n_moves

    return {
        "acpl": sum(cp_losses) / n_moves,
        "mean_wc_drop": sum(wc_drops) / n_moves,
        "good_move_rate": 1 - rate(config.INACCURACY_THRESHOLD),
        "inaccuracy_rate": rate(config.INACCURACY_THRESHOLD) - rate(config.MISTAKE_THRESHOLD),
        "mistake_rate": rate(config.MISTAKE_THRESHOLD) - rate(config.BLUNDER_THRESHOLD),
        "blunder_rate": rate(config.BLUNDER_THRESHOLD),
        **{
            f"acpl_{phase}": _mean(
                [loss for loss, p in zip(cp_losses, own_phases, strict=False) if p == phase]
            )
            for phase in PHASES
        },
        "blunder_rate_low_clock": _mean([float(b) for b, low in moves if low]),
        "blunder_rate_with_time": _mean([float(b) for b, low in moves if not low]),
    }


def player_score(result: str, color: int) -> float | None:
    """Points the player scored: 1, 0.5 or 0 (``None`` if the result is unknown)."""
    white = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(result)
    if white is None:
        return None
    return white if color == 0 else 1 - white


def game_rows(game: Mapping, evals: Sequence[int] | None = None, part: str = "base") -> list[dict]:
    """The two player rows of one game (White first) for one part of the feature table."""
    phases = move_phases(game["moves_uci"])
    if part == "base":
        own = [player_clock_features(game, color, phases) for color in (0, 1)]
    elif part == "engine":
        if evals is None:
            raise ValueError("Engine features need the engine evaluations")
        own = [player_engine_features(game, color, phases, evals) for color in (0, 1)]
    else:
        raise ValueError(f"Unknown part: {part}")
    rows = []
    for color in (0, 1):
        row: dict = {"game_id": game["game_id"], "color": color}
        if part == "base":
            row |= {name: game[name] for name in GAME_FEATURES if name != "color"}
            row |= {"eco": game["eco"], "score": player_score(game["result"], color)}
            row |= {"termination": game["termination"]}
        row |= own[color] | {f"opp_{name}": value for name, value in own[1 - color].items()}
        rows.append(row)
    return rows


def build_part(games: pl.DataFrame, part: str, evals: pl.DataFrame | None = None) -> pl.DataFrame:
    """Feature rows of every game for one part (``base`` or ``engine``)."""
    if part == "engine":
        if evals is None:
            raise ValueError("Engine features need the engine evaluations")
        # The processed games carry Lichess' own (mostly missing) evaluations under the
        # same name; ours replace them.
        games = games.drop("evals_cp", strict=False).join(
            evals.select("game_id", "evals_cp"), on="game_id"
        )
    rows = [
        row
        for game in tqdm(games.iter_rows(named=True), total=games.height, desc=part)
        for row in game_rows(game, game.get("evals_cp"), part)
    ]
    return pl.DataFrame(rows, infer_schema_length=None).with_columns(pl.col("color").cast(pl.Int8))


def part_path(part: str, features_dir: Path = FEATURES_DIR) -> Path:
    return features_dir / f"{part}.parquet"


@lru_cache(maxsize=4)
def load_player_features(parts: tuple[str, ...], features_dir: Path = FEATURES_DIR) -> pl.DataFrame:
    """Feature rows of the given parts, joined on ``game_id`` and ``color``."""
    frames = [pl.read_parquet(part_path(part, features_dir)) for part in parts]
    table = frames[0]
    for frame in frames[1:]:
        table = table.join(frame, on=KEYS, how="left")
    return table


def parts_for(groups: Sequence[str]) -> tuple[str, ...]:
    """Parts of the feature table needed by the given groups."""
    return tuple(part for part, members in PARTS.items() if set(groups) & set(members))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--part", choices=list(PARTS), required=True)
    parser.add_argument("--limit", type=int, help="only the first N games (smoke test)")
    parser.add_argument("--out", type=Path, default=FEATURES_DIR)
    args = parser.parse_args()

    games = pl.concat([load_split(split) for split in SPLITS]).sort("game_id")
    if args.limit:
        games = games.head(args.limit)
    evals = None
    if args.part == "engine":
        from src.features.engine_eval import load_engine_evals

        evals = load_engine_evals()
        missing = games.height - games.join(evals, on="game_id").height
        if missing:
            raise RuntimeError(f"{missing} games have no engine evaluation yet")
    table = build_part(games, args.part, evals)
    args.out.mkdir(parents=True, exist_ok=True)
    path = part_path(args.part, args.out)
    if args.limit:
        path = path.with_name(f"{args.part}_limit{args.limit}.parquet")
    table.write_parquet(path)
    print(f"Saved {table.height:,} player rows x {table.width} columns to {path}")


if __name__ == "__main__":
    main()
