"""Step through a game: the board, the last move and the clocks after any half-move."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import chess
import chess.svg


@dataclass
class Position:
    board: chess.Board
    last_move: chess.Move | None
    white_clock: float | None  # seconds left after the half-move, None before the first one
    black_clock: float | None


def position_at(moves_uci: Sequence[str], clocks: Sequence[float], ply: int) -> Position:
    """The position after ``ply`` half-moves (0 = the initial position)."""
    if not 0 <= ply <= len(moves_uci):
        raise IndexError(f"ply {ply} outside 0..{len(moves_uci)}")
    board = chess.Board()
    for move in moves_uci[:ply]:
        board.push_uci(move)
    # Clock i belongs to half-move i: even indices are White's moves, odd ones Black's.
    white = [clocks[i] for i in range(0, ply, 2)]
    black = [clocks[i] for i in range(1, ply, 2)]
    return Position(
        board=board,
        last_move=board.peek() if ply else None,
        white_clock=white[-1] if white else None,
        black_clock=black[-1] if black else None,
    )


def san_moves(moves_uci: Sequence[str]) -> list[str]:
    """The moves in standard algebraic notation (``e4``, ``Nf3``, ``O-O`` ...)."""
    board = chess.Board()
    san = []
    for move in moves_uci:
        parsed = chess.Move.from_uci(move)
        san.append(board.san(parsed))
        board.push(parsed)
    return san


def move_list(san: Sequence[str]) -> str:
    """``1. e4 e5 2. Nf3 ...``"""
    return " ".join(
        f"{i // 2 + 1}. {move}" if i % 2 == 0 else move for i, move in enumerate(san)
    )


def format_clock(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def board_svg(position: Position, size: int = 420, flipped: bool = False) -> str:
    return chess.svg.board(
        position.board,
        lastmove=position.last_move,
        check=position.board.king(position.board.turn) if position.board.is_check() else None,
        orientation=chess.BLACK if flipped else chess.WHITE,
        size=size,
    )
