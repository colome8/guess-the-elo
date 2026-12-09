"""Split the games into train, validation and test, by time and by player.

Why by player: many players appear in several games. If the same player were in train and
test, a model could learn *who* plays (favourite openings, clock habits) instead of *how well*,
and since both players of a game have similar ratings, recognising one of them is enough to
guess both. So every player belongs to exactly one set, and a game is used only if both of
its players belong to the same set.

Why by time: the test games are from a later month than the training games, as they would be
for a model deployed today and used next month.

Every player gets a *side*:

1. Players of the test month who never played before -> test (free: no game is lost).
   Players of the test month who also played earlier -> test with probability
   ``SPLIT_TEST_FRACTION``, decided by a hash of their id.
2. Of the rest, players of the validation month -> validation with probability
   ``SPLIT_VAL_FRACTION``.
3. Everyone else -> train.

A game goes to a set if both players are on that side and the game is from one of that set's
months. Other games are marked ``"unused"`` (kept for the leakage experiment, never for
training or evaluation).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from src import config
from src.data.load import load_games
from src.data.sampling import hash_uniform

SPLITS = ("train", "val", "test")
UNUSED = "unused"


def _players_by_month(games: pl.DataFrame) -> pl.DataFrame:
    """One row per player with the set of months in which they appear."""
    long = pl.concat(
        [
            games.select("month", player_id="white_id"),
            games.select("month", player_id="black_id"),
        ]
    )
    return long.group_by("player_id").agg(months=pl.col("month").unique())


def assign_player_sides(
    games: pl.DataFrame,
    test_months: list[str] = config.TEST_MONTHS,
    val_months: list[str] = config.VAL_MONTHS,
    test_fraction: float = config.SPLIT_TEST_FRACTION,
    val_fraction: float = config.SPLIT_VAL_FRACTION,
    seed: int = config.SEED,
) -> pl.DataFrame:
    """Side (``train``, ``val`` or ``test``) of every player: columns ``player_id, side``."""
    players = _players_by_month(games).with_columns(
        u_test=pl.col("player_id").map_elements(
            lambda p: hash_uniform(f"split-test:{p}", seed), return_dtype=pl.Float64
        ),
        u_val=pl.col("player_id").map_elements(
            lambda p: hash_uniform(f"split-val:{p}", seed), return_dtype=pl.Float64
        ),
        in_test=pl.col("months").list.set_intersection(test_months).list.len() > 0,
        in_val=pl.col("months").list.set_intersection(val_months).list.len() > 0,
        only_test=pl.col("months").list.set_difference(test_months).list.len() == 0,
    )
    side = (
        pl.when(pl.col("in_test") & (pl.col("only_test") | (pl.col("u_test") < test_fraction)))
        .then(pl.lit("test"))
        .when(pl.col("in_val") & (pl.col("u_val") < val_fraction))
        .then(pl.lit("val"))
        .otherwise(pl.lit("train"))
    )
    return players.select("player_id", side=side)


def split_games(
    games: pl.DataFrame,
    test_months: list[str] = config.TEST_MONTHS,
    val_months: list[str] = config.VAL_MONTHS,
    test_fraction: float = config.SPLIT_TEST_FRACTION,
    val_fraction: float = config.SPLIT_VAL_FRACTION,
    seed: int = config.SEED,
) -> pl.DataFrame:
    """Split of every game: columns ``game_id, month, split`` (train, val, test or unused)."""
    sides = assign_player_sides(games, test_months, val_months, test_fraction, val_fraction, seed)
    white = sides.rename({"player_id": "white_id", "side": "white_side"})
    black = sides.rename({"player_id": "black_id", "side": "black_side"})
    month = pl.col("month")
    allowed_month = (
        pl.when(pl.col("white_side") == "test")
        .then(month.is_in(test_months))
        .when(pl.col("white_side") == "val")
        .then(month.is_in(val_months))
        .otherwise(~month.is_in(test_months))
    )
    return (
        games.select("game_id", "month", "white_id", "black_id")
        .join(white, on="white_id")
        .join(black, on="black_id")
        .with_columns(
            split=pl.when((pl.col("white_side") == pl.col("black_side")) & allowed_month)
            .then(pl.col("white_side"))
            .otherwise(pl.lit(UNUSED))
        )
        .select("game_id", "month", "split")
        .sort("game_id")
    )


def random_game_split(splits: pl.DataFrame, seed: int = config.SEED) -> pl.DataFrame:
    """The leakage experiment's split: the games of train, val and test reassigned at random.

    Each set keeps its number of games, but games are drawn without looking at players or
    months, so a player's games can land in train and in test. Unused games stay unused.
    """
    used = splits.filter(pl.col("split") != UNUSED).sort("game_id")
    shuffled = used["split"].sample(fraction=1.0, shuffle=True, seed=seed)
    return pl.concat([
        used.with_columns(split=shuffled),
        splits.filter(pl.col("split") == UNUSED),
    ]).sort("game_id")


def overlapping_players(games: pl.DataFrame, splits: pl.DataFrame) -> dict[str, int]:
    """Number of players shared by each pair of sets (all must be zero)."""
    labelled = games.join(splits.select("game_id", "split"), on="game_id")
    players = {
        name: set(
            pl.concat(
                [
                    labelled.filter(pl.col("split") == name)["white_id"],
                    labelled.filter(pl.col("split") == name)["black_id"],
                ]
            ).to_list()
        )
        for name in SPLITS
    }
    return {
        f"{a}-{b}": len(players[a] & players[b])
        for i, a in enumerate(SPLITS)
        for b in SPLITS[i + 1 :]
    }


def format_report(games: pl.DataFrame, splits: pl.DataFrame) -> str:
    """Games per split, overall and per speed and 400-point rating band."""
    labelled = games.join(splits.select("game_id", "split"), on="game_id")
    total = labelled.group_by("split").len().sort("split")
    by_band = (
        labelled.with_columns(band=pl.col("rating_bucket") // 400 * 400)
        .group_by("speed", "band")
        .agg(*[(pl.col("split") == name).sum().alias(name) for name in (*SPLITS, UNUSED)])
        .sort("speed", "band")
    )
    lines = ["Games per split:"]
    lines += [f"  {split:<7}{n:>9,}  ({n / labelled.height:.1%})" for split, n in total.iter_rows()]
    lines.append(f"Players shared between sets: {overlapping_players(games, splits)}")
    lines.append("Games per speed and rating band (mean rating of both players):")
    with pl.Config(tbl_rows=-1, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):
        lines.append(str(by_band))
    return "\n".join(lines)


def load_split(
    split: str, splits_path: Path = config.SPLITS_PATH, processed_dir: Path = config.PROCESSED_DIR
) -> pl.DataFrame:
    """Games of one split (``train``, ``val``, ``test`` or ``unused``)."""
    splits = pl.read_parquet(splits_path)
    months = splits.filter(pl.col("split") == split)["month"].unique().sort().to_list()
    ids = splits.filter(pl.col("split") == split).select("game_id")
    return load_games(months, processed_dir).join(ids, on="game_id")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--random-by-game", action="store_true",
                        help="write the leakage experiment's split (needs the real split first)")
    args = parser.parse_args()

    if args.random_by_game:
        games = load_games(config.TRAIN_VAL_MONTHS + config.TEST_MONTHS)
        splits = random_game_split(pl.read_parquet(config.SPLITS_PATH))
        out = args.out or config.RANDOM_SPLITS_PATH
        splits.write_parquet(out)
        print(format_report(games, splits))
        print(f"Saved {splits.height:,} rows to {out}")
        return
    args.out = args.out or config.SPLITS_PATH

    games = load_games(config.TRAIN_VAL_MONTHS + config.TEST_MONTHS)
    splits = split_games(games)
    if any(overlapping_players(games, splits).values()):
        raise RuntimeError("Some players appear in more than one set")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    splits.write_parquet(args.out)
    print(format_report(games, splits))
    print(f"Saved {splits.height:,} rows to {args.out}")


if __name__ == "__main__":
    main()
