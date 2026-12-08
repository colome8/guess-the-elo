"""Lightweight PGN parsing tailored to the Lichess database exports.

The pipeline reads tens of millions of games, so parsing is split in two steps:

1. ``iter_raw_games`` groups text lines into games and parses only the headers
   (cheap string work). Most games are discarded at this point by the filters.
2. ``parse_movetext`` runs only on the games we keep. It replays the moves with
   python-chess (to validate them and convert SAN to UCI) and extracts the clock
   (``%clk``) and engine evaluation (``%eval``) annotations.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import chess

# Mate scores are mapped to a large centipawn value with the sign of the winning side.
MATE_SCORE_CP = 10_000

_HEADER_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]$')
_TOKEN_RE = re.compile(
    r"\{(?P<comment>[^}]*)\}"
    r"|(?P<result>1-0|0-1|1/2-1/2|\*)"
    r"|(?P<move_number>\d+\.(?:\.\.)?)"
    r"|(?P<nag>\$\d+)"
    r"|(?P<san>[^\s{}]+)"
)
_CLOCK_RE = re.compile(r"\[%clk (\d+):(\d{1,2}):(\d{1,2}(?:\.\d+)?)\]")
_EVAL_RE = re.compile(r"\[%eval (#?-?\d+(?:\.\d+)?)(?:,\d+)?\]")


@dataclass
class RawGame:
    """A game as read from the file: parsed headers plus the unparsed movetext."""

    headers: dict[str, str]
    movetext: str


@dataclass
class ParsedMoves:
    """Per-ply sequences extracted from the movetext (all lists have the same length)."""

    uci: list[str]
    clocks: list[float | None]  # remaining clock (seconds) after each move
    evals: list[int | None]  # evaluation after each move, centipawns from White's view


def parse_header_line(line: str) -> tuple[str, str] | None:
    """Parse a line such as ``[WhiteElo "1500"]`` into ``("WhiteElo", "1500")``."""
    match = _HEADER_RE.match(line)
    if match is None:
        return None
    return match.group(1), match.group(2).replace('\\"', '"')


def iter_raw_games(lines: Iterable[str], drop_last: bool = False) -> Iterator[RawGame]:
    """Group PGN lines into games.

    Everything before the first ``[Event`` line is skipped, which also discards the
    incomplete game at the start of a window. With ``drop_last=True`` the final game
    is not returned, because a window usually cuts it in the middle.
    """
    headers: dict[str, str] | None = None
    movetext_lines: list[str] = []

    for raw_line in lines:
        line = raw_line.strip()
        if line.startswith("[Event "):
            if headers is not None:
                yield RawGame(headers, " ".join(movetext_lines))
            headers, movetext_lines = {}, []
        if headers is None or not line:
            continue
        if line.startswith("["):
            parsed = parse_header_line(line)
            if parsed is not None:
                headers[parsed[0]] = parsed[1]
        else:
            movetext_lines.append(line)

    if headers is not None and not drop_last:
        yield RawGame(headers, " ".join(movetext_lines))


def parse_clock(text: str) -> float:
    """Convert a ``%clk`` value such as ``0:05:03`` to seconds."""
    hours, minutes, seconds = text.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def parse_eval(text: str) -> int:
    """Convert a ``%eval`` value to centipawns from White's point of view.

    ``"0.35"`` -> 35, ``"-1.2"`` -> -120, ``"#3"`` -> +MATE_SCORE_CP, ``"#-2"`` -> -MATE_SCORE_CP.
    """
    if text.startswith("#"):
        return -MATE_SCORE_CP if text.startswith("#-") else MATE_SCORE_CP
    return round(float(text) * 100)


def parse_movetext(movetext: str) -> ParsedMoves:
    """Replay the moves and extract UCI moves, clocks and evaluations.

    Raises ``ValueError`` if a move is illegal or the movetext has variations.
    Lichess annotation symbols (``?!``, ``??``...) are ignored.
    """
    board = chess.Board()
    uci: list[str] = []
    clocks: list[float | None] = []
    evals: list[int | None] = []

    for match in _TOKEN_RE.finditer(movetext):
        kind = match.lastgroup
        if kind == "comment":
            if not uci:  # comment before the first move: nothing to attach it to
                continue
            comment = match.group("comment")
            clock_match = _CLOCK_RE.search(comment)
            if clock_match:
                clocks[-1] = parse_clock(":".join(clock_match.groups()))
            eval_match = _EVAL_RE.search(comment)
            if eval_match:
                evals[-1] = parse_eval(eval_match.group(1))
        elif kind == "san":
            san = match.group("san").rstrip("?!")
            if san.startswith("("):
                raise ValueError("Variations are not supported")
            move = board.parse_san(san)  # raises a ValueError subclass if illegal
            uci.append(move.uci())
            board.push(move)
            clocks.append(None)
            evals.append(None)
        # move numbers, NAGs and the result need no handling

    return ParsedMoves(uci=uci, clocks=clocks, evals=evals)
