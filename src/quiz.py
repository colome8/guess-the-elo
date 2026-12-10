"""The "Guess the Elo" quiz: build its bundle of games and keep the score of human vs. model.

The bundle holds test games only (players never seen in training) with the served model's
saved test predictions, so the comparison is honest and the quiz needs no Stockfish. Game and
player ids are dropped: with the Lichess game id anyone could look the ratings up.

Games are drawn evenly across the rating buckets, so the quiz has as many 900s as 2300s
(the test set itself is stratified the same way).

    python -m src.quiz                 # 300 games -> app/assets/quiz_games.parquet
    python -m src.quiz --limit 5000    # quick run on the first test games
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from src import config
from src.data.split import load_split
from src.features.engine_eval import load_engine_evals

COLORS = {0: "white", 1: "black"}
GAME_COLUMNS = [
    "speed", "base_seconds", "increment_seconds", "eco", "opening", "result", "termination",
    "num_plies", "moves_uci", "clocks", "white_elo", "black_elo",
]
# Our Stockfish evaluations (one per position, ENGINE_NODES nodes): the model's engine input,
# shown to the human as an evaluation bar so both play with the same information.
ENGINE_COLUMN = "engine_cp"
PREDICTION_COLUMNS = [f"{c}_{v}" for c in COLORS.values() for v in ("pred", "q10", "q90")]
QUIZ_COLUMNS = ["quiz_id", "model", *GAME_COLUMNS, ENGINE_COLUMN, *PREDICTION_COLUMNS]


def wide_predictions(predictions: pl.DataFrame) -> pl.DataFrame:
    """One row per game: ``game_id, white_pred, white_q10, ..., black_q90``."""
    parts = [
        predictions.filter(pl.col("color") == color).select(
            "game_id", *[pl.col(v).alias(f"{name}_{v}") for v in ("pred", "q10", "q90")]
        )
        for color, name in COLORS.items()
    ]
    return parts[0].join(parts[1], on="game_id")


def quiz_games(
    games: pl.DataFrame,
    predictions: pl.DataFrame,
    evals: pl.DataFrame,
    model: str,
    n: int = config.QUIZ_GAMES,
    seed: int = config.SEED,
) -> pl.DataFrame:
    """``n`` games spread evenly over the rating buckets, shuffled, without any id."""
    pool = games.join(wide_predictions(predictions), on="game_id").join(
        evals.select("game_id", pl.col("evals_cp").alias(ENGINE_COLUMN)), on="game_id"
    )
    per_bucket = math.ceil(n / pool["rating_bucket"].n_unique())
    picked = (
        pool.sample(fraction=1.0, shuffle=True, seed=seed)
        .with_columns(rank=pl.int_range(pl.len()).over("rating_bucket"))
        .filter(pl.col("rank") < per_bucket)
    )
    picked = picked.sample(min(n, picked.height), shuffle=True, seed=seed)
    return picked.with_columns(
        quiz_id=pl.format("{}", pl.int_range(1, pl.len() + 1)).str.zfill(3),
        model=pl.lit(model),
    ).select(QUIZ_COLUMNS)


def load_quiz(path: Path | None = None) -> pl.DataFrame:
    return pl.read_parquet(path or config.QUIZ_PATH)


# --- Score ----------------------------------------------------------------------------------------


@dataclass
class Round:
    """One answered game; errors are per player, in rating points."""

    quiz_id: str
    guess: dict[str, int]  # colour -> rating guessed by the human
    true: dict[str, int]
    model: dict[str, float]

    def human_errors(self) -> list[float]:
        return [abs(self.guess[c] - self.true[c]) for c in COLORS.values()]

    def model_errors(self) -> list[float]:
        return [abs(self.model[c] - self.true[c]) for c in COLORS.values()]

    def record(self) -> dict:
        """The answer as saved: no personal data, only the quiz game and the numbers."""
        return {
            "quiz_id": self.quiz_id,
            **{f"guess_{c}": self.guess[c] for c in COLORS.values()},
            **{f"true_{c}": self.true[c] for c in COLORS.values()},
            **{f"model_{c}": round(self.model[c], 1) for c in COLORS.values()},
        }


def make_round(game: dict, guess_white: int, guess_black: int) -> Round:
    """A round from a bundle row (``df.row(i, named=True)``) and the human's guesses."""
    return Round(
        quiz_id=game["quiz_id"],
        guess={"white": int(guess_white), "black": int(guess_black)},
        true={c: int(game[f"{c}_elo"]) for c in COLORS.values()},
        model={c: float(game[f"{c}_pred"]) for c in COLORS.values()},
    )


@dataclass
class Scoreboard:
    rounds: list[Round] = field(default_factory=list)

    def add(self, round_: Round) -> None:
        self.rounds.append(round_)

    def human_mae(self) -> float | None:
        errors = [e for r in self.rounds for e in r.human_errors()]
        return sum(errors) / len(errors) if errors else None

    def model_mae(self) -> float | None:
        errors = [e for r in self.rounds for e in r.model_errors()]
        return sum(errors) / len(errors) if errors else None

    def human_wins(self) -> int:
        """Rounds where the human's two guesses were closer, on average, than the model's."""
        return sum(sum(r.human_errors()) < sum(r.model_errors()) for r in self.rounds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n", type=int, default=config.QUIZ_GAMES)
    parser.add_argument("--model", default=config.MAIN_MODEL)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N test games")
    parser.add_argument("--out", type=Path, default=config.QUIZ_PATH)
    args = parser.parse_args()

    games = load_split("test")
    if args.limit:
        games = games.head(args.limit)
    predictions = pl.read_parquet(config.PREDICTIONS_DIR / f"{args.model}_test.parquet")
    evals = load_engine_evals().filter(pl.col("nodes") == config.ENGINE_NODES)
    quiz = quiz_games(games, predictions, evals, args.model, n=args.n)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    quiz.write_parquet(args.out)
    errors = pl.concat(
        [(quiz[f"{c}_pred"] - quiz[f"{c}_elo"]).abs() for c in COLORS.values()]
    )
    print(f"Saved {quiz.height} games to {args.out} ({args.out.stat().st_size / 1e3:.0f} kB)")
    print(f"Mean rating {quiz['white_elo'].mean():.0f}/{quiz['black_elo'].mean():.0f}, "
          f"model MAE on these games {errors.mean():.1f}")


if __name__ == "__main__":
    main()
