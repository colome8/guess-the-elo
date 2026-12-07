from src import config
from src.data.ingest import format_report, ingest_month, load_month, player_id
from tests.conftest import compress_in_frames

VALID_GAMES = {"c4CXLdRD", "IfpLcmIp", "synSWISS"}


def _run(tmp_path, data, calls, n_windows=1):
    def fake_fetch(start, end):
        calls.append((start, end))
        return data[start : end + 1]

    return ingest_month(
        "2026-11",
        out_dir=tmp_path,
        n_windows=n_windows,
        window_bytes=len(data),
        n_pilot_windows=1,
        n_connections=1,
        fetch=fake_fetch,
        file_size=len(data),
    )


def test_ingest_month_end_to_end(tmp_path, sample_pgn_text):
    data = compress_in_frames(sample_pgn_text, n_frames=2)
    calls: list = []
    month_dir = _run(tmp_path, data, calls)
    games, stats = load_month(month_dir)  # also validates the pandera schema

    assert set(games["game_id"]) == VALID_GAMES
    assert stats["read"] == 9
    assert stats["saved"] == 3
    for reason in ("termination", "speed", "provisional", "bot", "no_clock", "too_short"):
        assert stats[f"rejected_{reason}"] == 1, reason
    assert len(calls) == 1  # the pilot window is reused in the main pass
    assert "saved" in format_report(stats)

    row = games.filter(games["game_id"] == "c4CXLdRD").row(0, named=True)
    assert row["speed"] == "blitz"
    assert (row["white_elo"], row["black_elo"]) == (1165, 1195)
    assert row["rating_bucket"] == 1100
    assert row["num_plies"] == len(row["moves_uci"]) == 89
    assert row["has_eval"] is True
    assert row["white_id"] == player_id("PLAYER_01")  # hashed, case-insensitive


def test_ingest_month_does_not_store_forbidden_raw_columns(tmp_path, sample_pgn_text):
    games, _ = load_month(_run(tmp_path, compress_in_frames(sample_pgn_text, 1), []))
    raw_forbidden = {"WhiteElo", "BlackElo", "WhiteRatingDiff", "BlackRatingDiff", "White", "Black"}
    assert not raw_forbidden & set(games.columns)
    assert "player_01" not in games["white_id"].to_list()
    assert set(config.TARGET_COLUMNS) <= set(games.columns)


def test_ingest_month_resumes_without_downloading_again(tmp_path, sample_pgn_text):
    data = compress_in_frames(sample_pgn_text, n_frames=2)
    calls: list = []
    _run(tmp_path, data, calls)
    _run(tmp_path, data, calls)
    assert len(calls) == 1


def test_ingest_month_with_several_windows(tmp_path, sample_pgn_text):
    data = compress_in_frames(sample_pgn_text, n_frames=6)
    games, stats = load_month(_run(tmp_path, data, [], n_windows=3))
    # Games cut by window boundaries are lost, but nothing is duplicated or invalid.
    assert set(games["game_id"]) <= VALID_GAMES
    assert games["game_id"].is_unique().all()
    assert stats["read"] < 9
