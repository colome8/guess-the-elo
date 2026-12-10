"""Step through a game: the board, the last move and the clocks after any half-move."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import chess
import chess.svg

from src.data.pgn import MATE_SCORE_CP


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


def ending(moves_uci: Sequence[str], result: str, termination: str | None) -> str:
    """How the game ended, in words. Lichess only says ``Normal`` or ``Time forfeit``, so the
    rest comes from the final position (no mate and a decisive result means a resignation)."""
    board = chess.Board()
    for move in moves_uci:
        board.push_uci(move)
    winner = {"1-0": "White", "0-1": "Black"}.get(result)
    loser = {"White": "Black", "Black": "White"}.get(winner or "")
    if board.is_checkmate() and winner:
        return f"{winner} won by checkmate"
    if termination == "Time forfeit":
        if winner:
            return f"{loser} lost on time"
        return "Draw: time ran out, but the opponent had no mating material"
    if winner:
        return f"{loser} resigned"
    if board.is_stalemate():
        return "Draw by stalemate"
    if board.is_insufficient_material():
        return "Draw: insufficient material"
    if board.is_repetition(3):
        return "Draw by threefold repetition"
    if board.is_fifty_moves():
        return "Draw by the fifty-move rule"
    return "Draw by agreement"


def white_share(eval_cp: float) -> float:
    """Share of the evaluation bar that is White's (0..1), from White's winning chances.

    Uses the Lichess formula: 50 + 50 * (2 / (1 + exp(-0.00368208 * cp)) - 1) percent.
    """
    return 1 / (1 + math.exp(-0.00368208 * eval_cp))


def format_eval(eval_cp: int) -> str:
    if abs(eval_cp) >= MATE_SCORE_CP:  # mates are stored as a large score
        return "M" if eval_cp > 0 else "-M"
    pawns = round(eval_cp / 100, 1)
    return "0.0" if pawns == 0 else f"{pawns:+.1f}"
