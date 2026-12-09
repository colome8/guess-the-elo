"""Small transformer encoder over the half-moves of a game.

Step by step, for a batch of ``B`` games of ``L`` half-moves:

1. As in the GRU, each move id goes through an embedding, is joined with the numeric
   features of the half-move and projected to ``d_model`` numbers: ``(B, L, d_model)``.
2. Attention by itself treats the moves as an unordered set, so the order is added in one
   of two ways (``positions``):

   * ``"learned"``: a learned **position embedding** is added, one vector for position 0,
     another for position 1, ... The network has to learn from data which positions are
     close to each other.
   * ``"alibi"`` (*Attention with Linear Biases*): no position vectors; instead, before the
     softmax, every attention score between half-moves ``i`` and ``j`` is lowered by
     ``slope * |i - j|``. Nearby half-moves are favoured from the start. Each head has its
     own slope (1/4, 1/16, ... for 4 heads), so one head looks mostly at its neighbours and
     another almost anywhere in the game.
3. Each **encoder layer** lets every half-move look at all the others at once. For each
   half-move, *self-attention* computes a weight for every other half-move (how relevant it
   is, the weights add up to 1) and takes the weighted mix of their vectors. With 4 *heads*
   this is done 4 times in parallel with different weights, so one head can follow the
   clock while another follows the engine losses. Padding is masked out: no half-move ever
   gives weight to a padding position. A small feed-forward network then transforms each
   half-move on its own. Both steps are residual (``x + f(x)``) with layer normalisation
   first ("pre-norm"), which keeps training stable.
4. The output ``(B, L, d_model)`` is pooled per player and passed to the shared
   :class:`~src.models.sequence.PlayerHead`, exactly as in the GRU, so the two networks
   differ only in how they read the sequence.

Set ``keep_attention = True`` to store the attention weights of the last forward pass in
``attention`` (one ``(B, heads, L, L)`` tensor per layer), e.g. to plot them.
"""

from __future__ import annotations

import torch
from torch import nn

from src import config
from src.models.dataset import PAD
from src.models.sequence import PlayerHead, pool_by_color


class EncoderLayer(nn.Module):
    """Pre-norm self-attention + feed-forward block that can return its attention weights."""

    def __init__(self, d_model: int, heads: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        padding: torch.Tensor,
        need_weights: bool = False,
        bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``bias``, if given, is added to the attention scores and already masks the padding."""
        h = self.norm_attention(x)
        masks = {"attn_mask": bias} if bias is not None else {"key_padding_mask": padding}
        mixed, weights = self.attention(
            h, h, h, need_weights=need_weights, average_attn_weights=False, **masks
        )
        x = x + self.dropout(mixed)
        x = x + self.dropout(self.ff(self.norm_ff(x)))
        return x, weights


class TransformerNet(nn.Module):
    positions = "learned"  # default for networks pickled before ``positions`` existed

    def __init__(
        self,
        vocab_size: int,
        n_ply_features: int,
        n_context: int,
        emb_dim: int = 64,
        d_model: int = 128,
        layers: int = 2,
        heads: int = 4,
        ff_dim: int = 256,
        dropout: float = 0.1,
        head_hidden: int = 128,
        max_positions: int = config.SEQ_MAX_PLIES,
        positions: str = "learned",
    ) -> None:
        super().__init__()
        if positions not in ("learned", "alibi"):
            raise ValueError(f"unknown positions {positions!r}")
        self.positions = positions
        self.heads = heads
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.project = nn.Linear(emb_dim + n_ply_features, d_model)
        if positions == "learned":
            self.position = nn.Embedding(max_positions, d_model)
        else:
            slopes = 2.0 ** (-8.0 * torch.arange(1, heads + 1) / heads)
            self.register_buffer("alibi_slopes", slopes)
            self.max_positions = max_positions
        self.input_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            EncoderLayer(d_model, heads, ff_dim, dropout) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(d_model)
        # Mean and max per player, each of size d_model.
        self.head = PlayerHead(2 * d_model, n_context, head_hidden, dropout)
        self.keep_attention = False
        self.attention: list[torch.Tensor] = []

    def forward(
        self,
        moves: torch.Tensor,  # (B, L) move ids
        plies: torch.Tensor,  # (B, L, n_ply_features)
        lengths: torch.Tensor,  # (B,)
        context: torch.Tensor,  # (B, n_context)
    ) -> torch.Tensor:
        positions = torch.arange(moves.shape[1], device=moves.device)
        padding = positions.unsqueeze(0) >= lengths.unsqueeze(1)  # (B, L), True = padding
        x = self.project(torch.cat([self.embedding(moves), plies], dim=-1))
        bias = None
        if self.positions == "learned":
            x = x + self.position(positions)
        else:
            bias = self.alibi_bias(padding)
        x = self.input_dropout(x)
        self.attention = []
        for layer in self.layers:
            x, weights = layer(x, padding, need_weights=self.keep_attention, bias=bias)
            if self.keep_attention:
                self.attention.append(weights.detach())
        return self.head(pool_by_color(self.norm(x), lengths), context)

    def alibi_bias(self, padding: torch.Tensor) -> torch.Tensor:
        """Scores added to attention: ``-slope * |i - j|``, and ``-inf`` for padding keys.

        Shape ``(B * heads, L, L)``, the 3-D mask format of ``nn.MultiheadAttention``.
        """
        batch, length = padding.shape
        if length > self.max_positions:
            raise IndexError(f"{length} half-moves, at most {self.max_positions}")
        positions = torch.arange(length, device=padding.device)
        distance = (positions[None, :] - positions[:, None]).abs()  # (L, L)
        bias = -self.alibi_slopes[:, None, None] * distance  # (heads, L, L)
        blocked = torch.zeros(padding.shape, device=padding.device).masked_fill(
            padding, float("-inf")
        )  # (B, L)
        bias = bias.unsqueeze(0) + blocked[:, None, None, :]  # (B, heads, L, L)
        return bias.reshape(batch * self.heads, length, length)
