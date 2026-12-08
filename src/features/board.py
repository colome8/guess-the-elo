"""Game phases from the board: opening, middlegame and endgame.

A move belongs to the

* **endgame** if at most ``ENDGAME_MAX_PIECES`` queens, rooks, bishops and knights (both
  colours together) are on the board before it is played (the rule Lichess uses);
* **opening** otherwise, if it is one of the first ``OPENING_PLIES`` half-moves;
* **middlegame** otherwise.
"""

from __future__ import annotations

from collections.abc import Sequence

import chess

OPENING_PLIES = 20
ENDGAME_MAX_PIECES = 6
PHASES = ("opening", "middlegame", "endgame")


def majors_and_minors(board: chess.Board) -> int:
    """Number of queens, rooks, bishops and knights on the board (both colours)."""
    return chess.popcount(board.occupied & ~board.pawns & ~board.kings)


def move_phases(moves_uci: Sequence[str]) -> list[str]:
    """Phase of every half-move, judged on the position before it is played."""
    board = chess.Board()
    phases = []
    for ply, move in enumerate(moves_uci):
        if majors_and_minors(board) <= ENDGAME_MAX_PIECES:
            phases.append("endgame")
        elif ply < OPENING_PLIES:
            phases.append("opening")
        else:
            phases.append("middlegame")
        board.push(chess.Move.from_uci(move))  # moves were validated when parsing the PGN
    return phases
