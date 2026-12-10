"""Engine evaluation (Stockfish) and engine-based move quality features.

Each position of a game is evaluated once with a fixed node limit; the loss of a move is
the evaluation before it minus the evaluation after it, from the mover's point of view.
A fixed *node* limit (not a time limit) makes the results reproducible on any machine,
and the same limit must be used for training and for the app.
"""

from __future__ import annotations

import hashlib
import math
import platform
import tarfile
import tempfile
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import chess
import chess.engine

from src import config
from src.data.pgn import MATE_SCORE_CP


def ensure_stockfish(path: Path | None = None) -> bool:
    """Make sure the Stockfish binary exists; on Linux x86-64, download the official build.

    Used by the deployed app, whose host has no Stockfish 19 package. The archive is checked
    against ``config.STOCKFISH_SHA256`` before anything is extracted. Returns whether the
    binary is there.
    """
    path = path or config.STOCKFISH_PATH
    if path.is_file():
        return True
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "stockfish.tar.gz"
        urllib.request.urlretrieve(config.STOCKFISH_URL, archive)  # fixed, trusted URL
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != config.STOCKFISH_SHA256:
            raise RuntimeError(f"Unexpected Stockfish archive (sha256 {digest})")
        with tarfile.open(archive) as tar:
            member = tar.extractfile(config.STOCKFISH_ARCHIVE_MEMBER)
            if member is None:
                raise RuntimeError("Stockfish binary not found in the archive")
            partial = path.with_suffix(".part")
            partial.write_bytes(member.read())
    partial.chmod(0o755)
    partial.replace(path)  # atomic: never a half-written binary at ``path``
    return True


def win_chances(cp: float) -> float:
    """Expected outcome in [-1, 1] for White given an evaluation (Lichess' formula)."""
    return 2 / (1 + math.exp(-0.00368208 * cp)) - 1


def open_engine(
    path: Path | None = None, hash_mb: int = config.ENGINE_HASH_MB
) -> chess.engine.SimpleEngine:
    """Start a single-threaded Stockfish process (default binary: ``config.STOCKFISH_PATH``)."""
    engine = chess.engine.SimpleEngine.popen_uci(str(path or config.STOCKFISH_PATH))
    engine.configure({"Threads": 1, "Hash": hash_mb})
    return engine


def _terminal_score(board: chess.Board) -> int | None:
    """Score of a finished position, without asking the engine."""
    if board.is_checkmate():
        return -MATE_SCORE_CP if board.turn == chess.WHITE else MATE_SCORE_CP
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    return None


def evaluate_game(
    engine: chess.engine.SimpleEngine, moves_uci: Sequence[str], nodes: int
) -> list[int]:
    """Evaluate the start position and the position after every move.

    Returns ``len(moves_uci) + 1`` evaluations in centipawns from White's point of view.
    Every game starts from a clean engine state (``ucinewgame`` clears the hash table), so
    the result does not depend on which games the process analysed before: it is
    reproducible and identical to analysing the game alone, as the app does.
    """
    board = chess.Board()
    game = object()  # a new game identity makes python-chess send "ucinewgame"
    evals: list[int] = []
    for i in range(len(moves_uci) + 1):
        if i > 0:
            board.push_uci(moves_uci[i - 1])
        score = _terminal_score(board)
        if score is None:
            info = engine.analyse(board, chess.engine.Limit(nodes=nodes), game=game)
            score = info["score"].white().score(mate_score=MATE_SCORE_CP)
        evals.append(score)
    return evals


def move_losses(evals: Sequence[int], color: int) -> tuple[list[float], list[float]]:
    """Centipawn loss and drop in winning chances of each move of one player.

    ``evals`` has one value per position (``n_moves + 1``). ``color`` is 0 for White and
    1 for Black. Evaluations are clipped to +-EVAL_CLIP_CP, so a mate counts as a large
    but finite advantage.
    """
    clipped = [max(-config.EVAL_CLIP_CP, min(config.EVAL_CLIP_CP, e)) for e in evals]
    sign = 1 if color == 0 else -1
    cp_losses, wc_drops = [], []
    for ply in range(color, len(clipped) - 1, 2):
        before, after = clipped[ply], clipped[ply + 1]
        cp_losses.append(max(0.0, sign * (before - after)))
        wc_drops.append(max(0.0, sign * (win_chances(before) - win_chances(after))))
    return cp_losses, wc_drops


def player_engine_stats(evals: Sequence[int], color: int) -> dict[str, float]:
    """Average centipawn loss and number of inaccuracies, mistakes and blunders."""
    cp_losses, wc_drops = move_losses(evals, color)
    n_moves = max(len(cp_losses), 1)
    blunders = sum(d >= config.BLUNDER_THRESHOLD for d in wc_drops)
    mistakes = sum(config.MISTAKE_THRESHOLD <= d < config.BLUNDER_THRESHOLD for d in wc_drops)
    inaccuracies = sum(
        config.INACCURACY_THRESHOLD <= d < config.MISTAKE_THRESHOLD for d in wc_drops
    )
    return {
        "acpl": sum(cp_losses) / n_moves,
        "inaccuracies": float(inaccuracies),
        "mistakes": float(mistakes),
        "blunders": float(blunders),
        "blunder_rate": blunders / n_moves,
    }
