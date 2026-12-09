"""Shared pieces of the sequence models (GRU now, transformer later).

A sequence network reads a whole game, one vector per half-move, and returns for each
player three quantiles of their rating, shape ``(batch, 2, 3)``. The pieces:

* :func:`pinball_loss`: the quantile loss, the same one LightGBM minimises.
* :func:`pool_by_color`: turns the per-move vectors into one summary per player (the mean
  and the maximum over that player's moves, ignoring the padding).
* :class:`PlayerHead`: a small network that maps *my summary + my opponent's summary +
  the time control* to my three quantiles. The same weights serve White and Black.
* :class:`SequenceModel`: encodes the games, trains a network with early stopping and
  predicts, behind the same ``fit``/``predict`` interface as the other models.

Ratings are scaled to ``(elo - 1500) / 500`` inside the network: neural networks train
best when inputs and outputs are small numbers around zero.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np
import polars as pl
import torch
from torch import nn

from src import config
from src.evaluate import predictions_frame
from src.features.engine_eval import attach_engine_evals, load_engine_evals
from src.models.dataset import (
    CONTEXT_FEATURES,
    EncodedGames,
    build_vocabulary,
    encode_games,
    ply_features,
)
from src.models.inputs import model_inputs

QUANTILES = (0.1, 0.5, 0.9)
RATING_CENTER, RATING_SCALE = 1500.0, 500.0
TRAIN_DEFAULTS = {
    "batch_size": 256,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "max_epochs": 30,
    "patience": 4,  # epochs without a better validation loss before stopping
    "grad_clip": 1.0,
    # None keeps the learning rate fixed; "cosine" warms it up linearly for
    # ``warmup_epochs`` and then lowers it along a cosine to 0 at ``max_epochs``.
    "lr_schedule": None,
    "warmup_epochs": 1,
}


def pinball_loss(pred: torch.Tensor, target: torch.Tensor, quantiles: torch.Tensor) -> torch.Tensor:
    """Mean quantile loss. ``pred`` is ``(B, 2, Q)``, ``target`` ``(B, 2)``.

    For quantile ``q`` an under-prediction of ``e`` costs ``q * e`` and an over-prediction
    ``(1 - q) * e``: with ``q = 0.9`` falling short costs 9 times more than overshooting.
    """
    error = target.unsqueeze(-1) - pred
    return torch.maximum(quantiles * error, (quantiles - 1) * error).mean()


def pool_by_color(states: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Mean and max of each player's move vectors: ``(B, L, H)`` -> ``(B, 2, 2H)``.

    White plays the even positions (0, 2, ...) and Black the odd ones; positions at or
    beyond ``lengths`` are padding and are ignored.
    """
    positions = torch.arange(states.shape[1], device=states.device)
    real = positions.unsqueeze(0) < lengths.unsqueeze(1)  # (B, L)
    pooled = []
    for color in (0, 1):
        mask = (real & (positions % 2 == color)).unsqueeze(-1)  # (B, L, 1)
        count = mask.sum(dim=1).clamp(min=1)
        mean = (states * mask).sum(dim=1) / count
        largest = states.masked_fill(~mask, torch.finfo(states.dtype).min).max(dim=1).values
        largest = torch.where(mask.any(dim=1), largest, torch.zeros_like(largest))
        pooled.append(torch.cat([mean, largest], dim=-1))
    return torch.stack(pooled, dim=1)


class PlayerHead(nn.Module):
    """``[my summary, opponent's summary, my colour, time control]`` -> my quantiles."""

    def __init__(self, pooled_dim: int, n_context: int, hidden: int, dropout: float,
                 n_quantiles: int = len(QUANTILES)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * pooled_dim + 1 + n_context, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_quantiles),
        )

    def forward(self, pooled: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        batch = pooled.shape[0]
        colour = torch.tensor([[0.0], [1.0]], device=pooled.device).expand(batch, 2, 1)
        x = torch.cat(
            [pooled, pooled.flip(1), colour, context.unsqueeze(1).expand(-1, 2, -1)], dim=-1
        )
        return self.net(x)


def lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Multiplier of the learning rate at a training step for the warmup + cosine schedule.

    It grows linearly from ~0 to 1 during the warmup (big early steps can scramble a
    freshly initialised attention layer) and then decays along half a cosine to 0, so the
    last epochs take small steps and settle into a minimum instead of bouncing around it.
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensors(encoded: EncodedGames, device: torch.device) -> dict[str, torch.Tensor]:
    tensors = {
        "moves": torch.from_numpy(encoded.moves),
        "plies": torch.from_numpy(encoded.plies),
        "lengths": torch.from_numpy(encoded.lengths),
        "context": torch.from_numpy(encoded.context),
    }
    if encoded.targets is not None:
        scaled = (encoded.targets - RATING_CENTER) / RATING_SCALE
        tensors["targets"] = torch.from_numpy(scaled.astype(np.float32))
    return {name: tensor.to(device) for name, tensor in tensors.items()}


NetBuilder = Callable[..., nn.Module]
EvalsLoader = Callable[[], pl.DataFrame]


class SequenceModel:
    """Train a sequence network on encoded games, with early stopping on validation."""

    def __init__(
        self,
        build_net: NetBuilder,
        use_engine: bool = True,
        net_params: dict | None = None,
        train_params: dict | None = None,
        max_plies: int = config.SEQ_MAX_PLIES,
        evals_loader: EvalsLoader = load_engine_evals,
    ) -> None:
        self.build_net = build_net
        self.use_engine = use_engine
        self.net_params = dict(net_params or {})
        self.train_params = TRAIN_DEFAULTS | (train_params or {})
        self.max_plies = max_plies
        self.evals_loader = evals_loader

    # -- data ---------------------------------------------------------------------------------
    def encode(self, games: pl.DataFrame, with_targets: bool = True) -> EncodedGames:
        if self.use_engine:
            with_evals = attach_engine_evals(games, self.evals_loader())
            if with_evals.height != games.height:
                raise ValueError(f"{games.height - with_evals.height} games have no engine evals")
            games = with_evals
        return encode_games(games, self.vocabulary_, self.max_plies, self.use_engine, with_targets)

    def _batches(self, n: int, shuffle: bool, generator: torch.Generator | None = None):
        size = self.train_params["batch_size"]
        order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
        for start in range(0, n, size):
            yield order[start : start + size]

    def _forward(self, data: dict[str, torch.Tensor], index: torch.Tensor) -> torch.Tensor:
        index = index.to(data["moves"].device)
        return self.net_(data["moves"][index], data["plies"][index], data["lengths"][index],
                         data["context"][index])

    # -- training -----------------------------------------------------------------------------
    def fit(self, games: pl.DataFrame, val: pl.DataFrame | None = None) -> SequenceModel:
        torch.manual_seed(config.SEED)
        generator = torch.Generator().manual_seed(config.SEED)
        device = default_device()
        self.vocabulary_ = build_vocabulary(model_inputs(games, ["moves_uci"])["moves_uci"])
        train = to_tensors(self.encode(games), device)
        valid = to_tensors(self.encode(val), device) if val is not None else None
        self.net_ = self.build_net(
            vocab_size=len(self.vocabulary_) + 2,
            n_ply_features=len(ply_features(self.use_engine)),
            n_context=len(CONTEXT_FEATURES),
            **self.net_params,
        ).to(device)
        quantiles = torch.tensor(QUANTILES, device=device)
        p = self.train_params
        optimizer = torch.optim.AdamW(
            self.net_.parameters(), lr=p["learning_rate"], weight_decay=p["weight_decay"]
        )
        scheduler = None
        if p["lr_schedule"] == "cosine":
            steps_per_epoch = math.ceil(len(train["moves"]) / p["batch_size"])
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(
                step, p["warmup_epochs"] * steps_per_epoch, p["max_epochs"] * steps_per_epoch
            ))
        elif p["lr_schedule"] is not None:
            raise ValueError(f"unknown lr_schedule {p['lr_schedule']!r}")
        self.history_: list[dict] = []
        best_loss, best_state, waited = float("inf"), None, 0
        for epoch in range(1, p["max_epochs"] + 1):
            start = time.perf_counter()
            self.net_.train()
            total, n_seen = 0.0, 0
            for index in self._batches(len(train["moves"]), shuffle=True, generator=generator):
                loss = pinball_loss(self._forward(train, index),
                                    train["targets"][index.to(device)], quantiles)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), p["grad_clip"])
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                total += loss.item() * len(index)
                n_seen += len(index)
            row = {"epoch": epoch, "train_loss": total / n_seen,
                   "learning_rate": optimizer.param_groups[0]["lr"]}
            if valid is not None:
                pred = self._predict_scaled(valid)
                row["val_loss"] = pinball_loss(pred, valid["targets"], quantiles).item()
                row["val_mae"] = RATING_SCALE * (
                    (pred[..., 1] - valid["targets"]).abs().mean().item()
                )
            row["seconds"] = time.perf_counter() - start
            self.history_.append(row)
            print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                             for k, v in row.items()), flush=True)
            if valid is None:
                continue
            if row["val_loss"] < best_loss:
                best_loss, waited = row["val_loss"], 0
                best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            else:
                waited += 1
                if waited >= p["patience"]:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.best_epoch_ = (
            min(self.history_, key=lambda r: r["val_loss"])["epoch"] if valid else epoch
        )
        self.net_.to("cpu")
        return self

    # -- prediction ---------------------------------------------------------------------------
    @torch.no_grad()
    def _predict_scaled(self, data: dict[str, torch.Tensor]) -> torch.Tensor:
        self.net_.eval()
        outputs = [self._forward(data, index)
                   for index in self._batches(len(data["moves"]), shuffle=False)]
        return torch.cat(outputs)

    def predict(self, games: pl.DataFrame) -> pl.DataFrame:
        return self.predict_encoded(self.encode(games, with_targets=False))

    def predict_encoded(self, encoded: EncodedGames) -> pl.DataFrame:
        """Predictions for games that are already encoded (e.g. with some inputs shuffled)."""
        device = default_device()
        self.net_.to(device)
        scaled = self._predict_scaled(to_tensors(encoded, device))
        self.net_.to("cpu")
        ratings = RATING_CENTER + RATING_SCALE * scaled.cpu().numpy()
        ratings = np.sort(ratings, axis=-1)  # the three outputs may cross
        return predictions_frame(
            encoded.game_ids, ratings[..., 1], ratings[..., 0], ratings[..., 2]
        )

    def describe(self) -> dict:
        return {
            "parameters": sum(p.numel() for p in self.net_.parameters()),
            "vocabulary": len(self.vocabulary_),
            "epochs": len(self.history_),
            "best_epoch": self.best_epoch_,
            "history": self.history_,
        }

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state.pop("evals_loader", None)  # a function; the default is restored on load
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.__dict__.setdefault("evals_loader", load_engine_evals)
