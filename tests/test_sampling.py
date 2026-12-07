import pytest

from src.data.sampling import (
    acceptance_probabilities,
    hash_uniform,
    is_sampled,
    rating_bucket,
    stratum_key,
)


def test_rating_bucket_uses_mean_rating():
    assert rating_bucket(1534, 1490) == 1500  # mean 1512
    assert rating_bucket(1600, 1600) == 1600
    assert rating_bucket(899, 900) == 800  # mean 899.5
    assert stratum_key("blitz", 1500) == "blitz_1500"


def test_hash_uniform_is_deterministic_and_in_range():
    assert hash_uniform("abc") == hash_uniform("abc")
    assert hash_uniform("abc") != hash_uniform("abd")
    assert hash_uniform("abc", seed=1) != hash_uniform("abc", seed=2)
    values = [hash_uniform(f"game{i}") for i in range(10_000)]
    assert all(0 <= v < 1 for v in values)


def test_sampling_rate_matches_probability():
    ids = [f"game{i}" for i in range(20_000)]
    rate = sum(is_sampled(game_id, 0.3) for game_id in ids) / len(ids)
    assert rate == pytest.approx(0.3, abs=0.02)
    assert all(is_sampled(game_id, 1.0) for game_id in ids[:100])
    assert not any(is_sampled(game_id, 0.0) for game_id in ids[:100])


def test_acceptance_probabilities():
    # Pilot read 1 of 10 windows, so counts are scaled by 10.
    probabilities = acceptance_probabilities({"common": 100, "rare": 10}, scale=10, quota=500)
    assert probabilities["common"] == pytest.approx(0.5)  # 500 / 1000
    assert probabilities["rare"] == 1.0  # only ~100 games expected: keep them all
