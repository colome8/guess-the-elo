from src.data.windows import ZSTD_MAGIC, iter_window_lines, window_ranges
from tests.conftest import compress_in_frames


def test_window_ranges_are_evenly_spaced():
    assert window_ranges(1000, 4, 100) == [(0, 99), (250, 349), (500, 599), (750, 849)]


def test_window_ranges_never_overlap():
    assert window_ranges(1000, 4, 500) == [(0, 249), (250, 499), (500, 749), (750, 999)]


def test_iter_window_lines_reads_all_frames(sample_pgn_text):
    data = compress_in_frames(sample_pgn_text, n_frames=3)
    assert "".join(iter_window_lines(data)) == sample_pgn_text


def test_iter_window_lines_starts_at_next_frame(sample_pgn_text):
    data = compress_in_frames(sample_pgn_text, n_frames=3)
    text = "".join(iter_window_lines(data[10:]))  # starts inside the first frame
    assert 0 < len(text) < len(sample_pgn_text)
    assert sample_pgn_text.endswith(text)


def test_iter_window_lines_handles_truncated_window(sample_pgn_text):
    data = compress_in_frames(sample_pgn_text, n_frames=3)
    text = "".join(iter_window_lines(data[:-100]))  # last frame is cut
    assert 0 < len(text) < len(sample_pgn_text)
    assert sample_pgn_text.startswith(text.rsplit("\n", 1)[0])


def test_iter_window_lines_skips_false_frame_marker(sample_pgn_text):
    data = b"junk" + ZSTD_MAGIC + b"not a real frame" + compress_in_frames(sample_pgn_text, 2)
    assert "".join(iter_window_lines(data)) == sample_pgn_text
