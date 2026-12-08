"""Game filters.

Filters are split by cost: ``header_reject_reason`` only looks at the PGN headers and
runs on every game; ``movetext_reject_reason`` does a cheap substring check on the raw
movetext. Each filter returns the reason for rejecting a game (or ``None``) so the
pipeline can log how many games were dropped and why.
"""

from __future__ import annotations

from src import config


def parse_time_control(time_control: str) -> tuple[int, int] | None:
    """Parse ``"300+3"`` into ``(300, 3)``; return ``None`` for ``"-"`` (correspondence)."""
    base, sep, increment = time_control.partition("+")
    if not sep or not base.isdigit() or not increment.isdigit():
        return None
    return int(base), int(increment)


def speed_category(base_seconds: int, increment_seconds: int) -> str:
    """Classify a time control the way Lichess does: by base + 40 * increment."""
    estimated_duration = base_seconds + 40 * increment_seconds
    for speed, limit in config.SPEED_LIMITS_SECONDS.items():
        if estimated_duration < limit:
            return speed
    return "classical"


def _to_int(value: str | None) -> int | None:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def header_reject_reason(headers: dict[str, str]) -> str | None:
    """Return why a game is rejected based on its headers, or ``None`` if it passes."""
    time_control = parse_time_control(headers.get("TimeControl", ""))
    if time_control is None:
        return "no_time_control"
    if speed_category(*time_control) not in config.ALLOWED_SPEEDS:
        return "speed"
    if headers.get("Termination") in config.EXCLUDED_TERMINATIONS:
        return "termination"
    titles = (headers.get("WhiteTitle"), headers.get("BlackTitle"))
    if any(title in config.EXCLUDED_TITLES for title in titles):
        return "bot"

    white_elo, black_elo = _to_int(headers.get("WhiteElo")), _to_int(headers.get("BlackElo"))
    if white_elo is None or black_elo is None:
        return "missing_rating"
    white_diff = _to_int(headers.get("WhiteRatingDiff"))
    black_diff = _to_int(headers.get("BlackRatingDiff"))
    if white_diff is None or black_diff is None:
        return "missing_rating_diff"
    if max(abs(white_diff), abs(black_diff)) > config.MAX_ABS_RATING_DIFF:
        return "provisional"
    if not config.RATING_MIN <= (white_elo + black_elo) / 2 < config.RATING_MAX:
        return "rating_out_of_range"
    return None


def movetext_reject_reason(movetext: str) -> str | None:
    """Cheap checks on the raw movetext, before replaying the moves.

    Lichess writes one ``%clk`` annotation per half-move, so counting them gives the
    game length without parsing the moves.
    """
    n_clocks = movetext.count("%clk")
    if n_clocks == 0:
        return "no_clock"
    if n_clocks < config.MIN_PLIES:
        return "too_short"
    return None
