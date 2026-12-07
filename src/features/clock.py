"""Clock-based features.

Lichess records the remaining clock after every half-move (``%clk``), including the
increment. The time a player spent on a move is therefore::

    spent = previous clock of that player - current clock + increment

Two Lichess details matter:

* The clock does not run for the first move of each player, so those moves cost ~0 s.
* In arena tournaments a player can "berserk": they start with half the base time and no
  increment. We detect it when the first recorded clock is well below the base time.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence

TIME_TROUBLE_FRACTION = 0.10  # less than 10% of the initial clock left
_BERSERK_FRACTION = 0.75


def _player_clocks(clocks: Sequence[float | None], color: int) -> list[float]:
    """Clocks after each move of one player (0 = White, 1 = Black), forward-filling gaps."""
    values: list[float] = []
    for clock in clocks[color::2]:
        if clock is None:
            if not values:
                continue
            clock = values[-1]
        values.append(clock)
    return values


def berserked(clocks: Sequence[float | None], base_seconds: int, color: int) -> bool:
    """Whether the player started with (roughly) half of the base time."""
    player = _player_clocks(clocks, color)
    return bool(player) and base_seconds > 0 and player[0] < _BERSERK_FRACTION * base_seconds


def time_spent(
    clocks: Sequence[float | None], base_seconds: int, increment_seconds: int, color: int
) -> list[float]:
    """Seconds spent by one player on each of their moves."""
    player = _player_clocks(clocks, color)
    if not player:
        return []
    berserk = berserked(clocks, base_seconds, color)
    increment = 0 if berserk else increment_seconds
    spent = [0.0]  # the first move of each player is not timed
    for previous, current in zip(player, player[1:], strict=False):
        spent.append(max(0.0, previous - current + increment))
    return spent


def player_clock_stats(
    clocks: Sequence[float | None], base_seconds: int, increment_seconds: int, color: int
) -> dict[str, float]:
    """Summary of how one player used the clock during the game."""
    player = _player_clocks(clocks, color)
    spent = time_spent(clocks, base_seconds, increment_seconds, color)
    berserk = berserked(clocks, base_seconds, color)
    initial = base_seconds / 2 if berserk else float(base_seconds)
    initial = max(initial, 1.0)
    timed = spent[1:] or [0.0]
    min_clock_fraction = min(player) / initial if player else 1.0
    return {
        "mean_move_time": statistics.fmean(timed),
        "std_move_time": statistics.pstdev(timed),
        "opening_time": sum(spent[:10]),
        "clock_used_fraction": (initial - player[-1]) / initial if player else 0.0,
        "min_clock_fraction": min_clock_fraction,
        "time_trouble": float(min_clock_fraction < TIME_TROUBLE_FRACTION),
        "berserk": float(berserk),
    }
