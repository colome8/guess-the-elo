"""Encode games as fixed-length sequences of half-moves for the sequence models.

A game becomes

* ``moves``: ``(max_plies,)`` integer ids of the UCI moves (``e2e4`` -> 57), padded with 0;
* ``plies``: ``(max_plies, n_ply_features)`` numbers describing each half-move: who moved,
  how far into the game, how much time it took, how much clock was left and, optionally,
  how much it lost according to the engine;
* ``context``: ``(n_context_features,)`` numbers about the whole game (time control);
* ``length``: how many of the ``max_plies`` positions are real moves (the rest is padding).

Stacking ``n`` games gives arrays of shape ``(n, max_plies)``, ``(n, max_plies, F)`` and so
on: one batch for the network. Games longer than ``max_plies`` keep their first half-moves.

Everything here is plain NumPy, so it can be tested and precomputed without PyTorch. Times
are relative to the player's initial clock, as in the LightGBM features, so that blitz and
rapid share one scale.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from src import config
from src.features.clock import berserked
from src.features.engine import move_losses, win_chances
from src.features.engine_eval import ENGINE_COLUMN
from src.models.inputs import model_inputs, targets

PAD, UNKNOWN = 0, 1  # reserved move ids
# Relative times are capped: with no base time (e.g. 0+3) the initial clock is ~0 and the
# ratios explode, and neural networks train badly on unbounded inputs.
MAX_RELATIVE_TIME = 2.0

GAME_COLUMNS = ["game_id", "speed", "base_seconds", "increment_seconds", "moves_uci", "clocks"]
CLOCK_PLY_FEATURES = ["is_black", "progress", "time_spent", "clock_left", "berserk"]
ENGINE_PLY_FEATURES = ["win_chance_before", "win_chance_drop", "cp_loss"]
CONTEXT_FEATURES = ["is_rapid", "base_minutes", "increment_seconds"]


def ply_features(use_engine: bool) -> list[str]:
    return CLOCK_PLY_FEATURES + (ENGINE_PLY_FEATURES if use_engine else [])


def build_vocabulary(games_moves: Iterable[Sequence[str]], min_count: int = 1) -> dict[str, int]:
    """Move -> id, from the training games only. Ids 0 and 1 are padding and unknown."""
    counts = Counter(move for moves in games_moves for move in moves)
    kept = sorted(move for move, n in counts.items() if n >= min_count)
    return {move: i for i, move in enumerate(kept, start=2)}


def initial_clock(clocks: Sequence[float | None], base_seconds: int, color: int) -> float:
    """Seconds on the player's clock at the start (half of the base time after a berserk)."""
    half = berserked(clocks, base_seconds, color)
    return max(base_seconds / 2 if half else float(base_seconds), 1.0)


def encode_plies(game: Mapping, max_plies: int, use_engine: bool) -> np.ndarray:
    """Per-half-move features of one game, shape ``(min(n_plies, max_plies), F)``."""
    moves, clocks = game["moves_uci"], game["clocks"]
    base, increment = game["base_seconds"], game["increment_seconds"]
    n = min(len(moves), max_plies)
    initial = [initial_clock(clocks, base, color) for color in (0, 1)]
    berserk = [float(berserked(clocks, base, color)) for color in (0, 1)]
    own_increment = [0.0 if berserk[c] else float(increment) for c in (0, 1)]
    if use_engine:
        evals = game[ENGINE_COLUMN]
        losses = [move_losses(evals, color) for color in (0, 1)]  # (cp losses, wc drops)

    out = np.zeros((n, len(ply_features(use_engine))), dtype=np.float32)
    last_clock = list(initial)  # clock of each player before their next move
    for ply in range(n):
        color, k = ply % 2, ply // 2  # k-th move of that player
        clock = clocks[ply] if clocks[ply] is not None else last_clock[color]
        # The first move of each player is not timed on Lichess.
        spent = 0.0 if k == 0 else max(0.0, last_clock[color] - clock + own_increment[color])
        last_clock[color] = clock
        row = [
            float(color),
            ply / max_plies,
            min(spent / initial[color], MAX_RELATIVE_TIME),
            min(clock / initial[color], MAX_RELATIVE_TIME),
            berserk[color],
        ]
        if use_engine:
            clipped = max(-config.EVAL_CLIP_CP, min(config.EVAL_CLIP_CP, evals[ply]))
            sign = 1.0 if color == 0 else -1.0
            row += [
                sign * win_chances(clipped),  # how good the position was for the mover
                losses[color][1][k],
                losses[color][0][k] / config.EVAL_CLIP_CP,
            ]
        out[ply] = row
    return out


def encode_context(game: Mapping) -> list[float]:
    return [
        float(game["speed"] == "rapid"),
        game["base_seconds"] / 60,
        float(game["increment_seconds"]),
    ]


@dataclass
class EncodedGames:
    """A set of games as padded arrays (one row per game)."""

    game_ids: list[str]
    moves: np.ndarray  # (n, max_plies) int64
    plies: np.ndarray  # (n, max_plies, n_ply_features) float32
    lengths: np.ndarray  # (n,) int64
    context: np.ndarray  # (n, n_context_features) float32
    targets: np.ndarray | None  # (n, 2) float32: White, Black; None at prediction time

    def __len__(self) -> int:
        return len(self.game_ids)


def encode_games(
    games: pl.DataFrame,
    vocabulary: Mapping[str, int],
    max_plies: int = config.SEQ_MAX_PLIES,
    use_engine: bool = True,
    with_targets: bool = True,
) -> EncodedGames:
    """Encode games for a sequence model.

    With ``use_engine`` the games need our engine evaluations in ``engine_cp`` (see
    ``src.features.engine_eval.attach_engine_evals``). Inputs go through the leakage gate.
    """
    columns = GAME_COLUMNS + ([ENGINE_COLUMN] if use_engine else [])
    table = model_inputs(games, columns)
    n, n_features = table.height, len(ply_features(use_engine))
    moves = np.full((n, max_plies), PAD, dtype=np.int64)
    plies = np.zeros((n, max_plies, n_features), dtype=np.float32)
    lengths = np.zeros(n, dtype=np.int64)
    context = np.zeros((n, len(CONTEXT_FEATURES)), dtype=np.float32)
    for i, game in enumerate(table.iter_rows(named=True)):
        encoded = encode_plies(game, max_plies, use_engine)
        length = len(encoded)
        moves[i, :length] = [vocabulary.get(m, UNKNOWN) for m in game["moves_uci"][:length]]
        plies[i, :length] = encoded
        lengths[i] = length
        context[i] = encode_context(game)
    return EncodedGames(
        game_ids=table["game_id"].to_list(),
        moves=moves,
        plies=plies,
        lengths=lengths,
        context=context,
        targets=targets(games).astype(np.float32) if with_targets else None,
    )
