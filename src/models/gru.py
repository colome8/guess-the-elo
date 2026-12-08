"""Bidirectional GRU over the half-moves of a game.

Step by step, for a batch of ``B`` games of ``L`` half-moves:

1. Each move id goes through an **embedding**: a learned table that turns ``e2e4`` into a
   vector of ``emb_dim`` numbers. Moves used in similar ways end up with similar vectors.
2. The embedding is joined with the numeric features of the half-move (time spent, clock,
   engine loss, ...) and projected to ``hidden`` numbers: ``(B, L, hidden)``.
3. A **GRU** reads the sequence in order and keeps a running memory, so the vector of move
   20 also reflects moves 1 to 19. Being *bidirectional*, a second GRU reads the game
   backwards, so each move also "knows" what happened next. Padding is skipped by packing
   the sequences: the backward pass of a 40-move game starts at move 40, not at the padding.
4. The output ``(B, L, 2 * hidden)`` is pooled per player and passed to the shared
   :class:`~src.models.sequence.PlayerHead`, which gives ``(B, 2, 3)`` quantiles.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.models.dataset import PAD
from src.models.sequence import PlayerHead, pool_by_color


class GruNet(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_ply_features: int,
        n_context: int,
        emb_dim: int = 64,
        hidden: int = 128,
        layers: int = 2,
        dropout: float = 0.1,
        head_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.project = nn.Sequential(nn.Linear(emb_dim + n_ply_features, hidden), nn.ReLU())
        self.gru = nn.GRU(
            hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        # Mean and max per player, each of size 2 * hidden (two directions).
        self.head = PlayerHead(4 * hidden, n_context, head_hidden, dropout)

    def forward(
        self,
        moves: torch.Tensor,  # (B, L) move ids
        plies: torch.Tensor,  # (B, L, n_ply_features)
        lengths: torch.Tensor,  # (B,)
        context: torch.Tensor,  # (B, n_context)
    ) -> torch.Tensor:
        x = self.project(torch.cat([self.embedding(moves), plies], dim=-1))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        states, _ = pad_packed_sequence(
            self.gru(packed)[0], batch_first=True, total_length=moves.shape[1]
        )
        return self.head(pool_by_color(states, lengths), context)
