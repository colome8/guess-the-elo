"""Stratified sampling by rating.

A simple random sample would be dominated by players rated 1200-1800, with very few
games at the extremes (800 or 2500). Instead, games are grouped into strata
(speed x 100-point bucket of the mean rating) and each stratum has a target quota.

The sample is taken in a single pass:

1. A few pilot windows estimate how many games each stratum has in the month.
2. Each stratum gets an acceptance probability ``p = min(1, quota / estimated_count)``.
3. A game is kept if a hash of its id, mapped to [0, 1), is below ``p``.

Using a hash instead of a random number generator makes the sample deterministic:
re-running (or resuming) the pipeline keeps exactly the same games.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

from src import config


def rating_bucket(white_elo: int, black_elo: int) -> int:
    """Lower bound of the 100-point bucket of the mean rating (e.g. 1534 -> 1500)."""
    mean = (white_elo + black_elo) / 2
    return int(mean // config.RATING_BUCKET_SIZE) * config.RATING_BUCKET_SIZE


def stratum_key(speed: str, bucket: int) -> str:
    """Stratum identifier, e.g. ``"blitz_1500"``."""
    return f"{speed}_{bucket}"


def hash_uniform(game_id: str, seed: int = config.SEED) -> float:
    """Map a game id to a deterministic pseudo-random number in [0, 1)."""
    digest = hashlib.blake2b(f"{seed}:{game_id}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


def acceptance_probabilities(
    pilot_counts: Mapping[str, int],
    scale: float,
    quota: int = config.QUOTA_PER_STRATUM,
) -> dict[str, float]:
    """Acceptance probability per stratum.

    ``scale`` extrapolates the pilot counts to the whole sample (number of windows that
    will be read / number of pilot windows). Strata not seen in the pilot are rare, so the
    caller should accept all their games (probability 1).
    """
    return {
        stratum: min(1.0, quota / (count * scale)) if count > 0 else 1.0
        for stratum, count in pilot_counts.items()
    }


def is_sampled(game_id: str, probability: float) -> bool:
    """Decide deterministically whether a game is part of the sample."""
    return hash_uniform(game_id) < probability
