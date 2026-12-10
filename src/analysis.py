"""Everything the game page shows about one game, computed in one call."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import polars as pl

from src.data.pgn import iter_raw_games
from src.models.baseline import Model
from src.models.online import needs_engine
from src.predict import GAME_SCHEMA, InvalidGame, game_row, predict, predict_by_move, read_game


@dataclass
class Analysis:
    model_name: str
    game: pl.DataFrame  # one row, schema of predict.GAME_SCHEMA
    names: dict[str, str]  # "white"/"black" -> Lichess username (display only)
    evals: list[int] | None  # our Stockfish evaluation of every position, if computed
    estimates: pl.DataFrame  # color, pred, q10, q90 (0 White, 1 Black)
    curve: pl.DataFrame  # plies, color, pred, q10, q90: the estimate after each half-move

    @property
    def row(self) -> dict:
        return self.game.row(0, named=True)


def analyze(
    pgn: str,
    model: Model,
    model_name: str,
    evaluate: Callable[[pl.DataFrame], pl.DataFrame],
) -> Analysis:
    """Read, evaluate and rate one game; ``read_game`` raises ``InvalidGame`` if it can't be.

    ``evaluate`` returns ``game_id, evals_cp`` (e.g. ``predict.engine_evals``); it is only
    called when the model uses engine inputs.
    """
    game = read_game(pgn)
    headers = next(iter_raw_games(pgn.splitlines())).headers
    evals = evaluate(game) if needs_engine(model) else None
    estimates = predict(model, game, evals).select("color", "pred", "q10", "q90").sort("color")
    return Analysis(
        model_name=model_name,
        game=game,
        names={"white": headers.get("White", "?"), "black": headers.get("Black", "?")},
        evals=evals["evals_cp"][0].to_list() if evals is not None else None,
        estimates=estimates,
        curve=predict_by_move(model, game, evals),
    )


USER_TABLE_SCHEMA = {
    "game_id": pl.String, "date": pl.String, "speed": pl.String, "color": pl.Int8,
    "opponent": pl.String, "user_result": pl.Float64, "pred": pl.Float64, "q10": pl.Float64,
    "q90": pl.Float64, "actual": pl.Int64,
}


@dataclass
class UserAnalysis:
    username: str
    games: pl.DataFrame  # one row per rated game: the user's side, estimate and actual rating
    rejected: dict[str, int]  # reason (predict.REJECT_MESSAGES key) -> number of games

    def summary(self) -> pl.DataFrame:
        """Per speed: games, mean estimate, mean actual rating and mean absolute error."""
        return (
            self.games.group_by("speed")
            .agg(
                games=pl.len(),
                estimate=pl.col("pred").mean(),
                actual=pl.col("actual").mean(),
                mean_abs_error=(pl.col("pred") - pl.col("actual")).abs().mean(),
            )
            .sort("speed")
        )


def analyze_user(
    pgn: str,
    username: str,
    model: Model,
    evaluate: Callable[[pl.DataFrame], pl.DataFrame],
    progress: Callable[[int, int], None] | None = None,
) -> UserAnalysis:
    """Rate the user's side of every game of a PGN text (e.g. ``lichess.fetch_user_games_pgn``).

    Games are evaluated one by one so that ``progress(done, total)`` can be reported.
    """
    rows, sides, rejected = [], [], {}
    for raw in iter_raw_games(pgn.splitlines()):
        headers = raw.headers
        is_white = headers.get("White", "").lower() == username.lower()
        is_black = headers.get("Black", "").lower() == username.lower()
        if not (is_white or is_black):
            continue
        try:
            row = game_row(raw)
        except InvalidGame as error:
            rejected[error.reason] = rejected.get(error.reason, 0) + 1
            continue
        color = 0 if is_white else 1
        rows.append(row)
        sides.append({
            "game_id": row["game_id"],
            "color": color,
            "date": f"{headers.get('UTCDate', '')} {headers.get('UTCTime', '')}".strip(),
            "opponent": headers.get("Black" if is_white else "White", "?"),
            "user_result": {"1-0": (1.0, 0.0), "0-1": (0.0, 1.0)}.get(
                row["result"], (0.5, 0.5))[color],
            "actual": row["white_elo" if is_white else "black_elo"],
        })
    games = pl.DataFrame(rows, schema=GAME_SCHEMA)
    side_frame = pl.DataFrame(sides, schema={
        "game_id": pl.String, "color": pl.Int8, "date": pl.String, "opponent": pl.String,
        "user_result": pl.Float64, "actual": pl.Int64,
    })
    if games.is_empty():
        return UserAnalysis(username, pl.DataFrame(schema=USER_TABLE_SCHEMA), rejected)

    evals = None
    if needs_engine(model):
        parts = []
        for i in range(games.height):
            parts.append(evaluate(games.slice(i, 1)))
            if progress:
                progress(i + 1, games.height)
        evals = pl.concat(parts)
    estimates = predict(model, games, evals)
    table = (
        side_frame.join(estimates, on=["game_id", "color"])
        .join(games.select("game_id", "speed"), on="game_id")
        .select(list(USER_TABLE_SCHEMA))
        .sort("date", descending=True)
    )
    return UserAnalysis(username, table, rejected)
