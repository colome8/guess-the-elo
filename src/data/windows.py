"""Read evenly spaced byte windows of a remote ``.pgn.zst`` file.

The Lichess monthly files (~30 GB) are compressed as a sequence of independent zstd
frames of a few MB each. A frame can be decompressed without the data before it, so we
can download any byte range with an HTTP ``Range`` request, jump to the first frame
inside it and read the games from there. Reading many small windows spread over the
month gives a sample that covers every day without downloading the whole file.
"""

from __future__ import annotations

import io
import logging
import time
from collections.abc import Iterator

import requests
import zstandard

from src import config

logger = logging.getLogger(__name__)

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"  # every zstd frame starts with these 4 bytes
_READ_SIZE = 1024 * 1024


def remote_file_size(url: str) -> int:
    """Size in bytes of a remote file, from the ``Content-Length`` of a HEAD request."""
    response = requests.head(url, timeout=config.HTTP_TIMEOUT_SECONDS, allow_redirects=True)
    response.raise_for_status()
    return int(response.headers["Content-Length"])


def window_ranges(file_size: int, n_windows: int, window_bytes: int) -> list[tuple[int, int]]:
    """Evenly spaced, non-overlapping byte ranges ``(start, end)`` (``end`` inclusive)."""
    stride = file_size / n_windows
    size = min(window_bytes, int(stride))
    ranges = []
    for i in range(n_windows):
        start = int(i * stride)
        end = min(start + size, file_size) - 1
        ranges.append((start, end))
    return ranges


def fetch_range(url: str, start: int, end: int) -> bytes:
    """Download bytes ``start..end`` (inclusive) of ``url``, retrying on network errors."""
    headers = {"Range": f"bytes={start}-{end}"}
    for attempt in range(1, config.HTTP_RETRIES + 1):
        try:
            response = requests.get(url, headers=headers, timeout=config.HTTP_TIMEOUT_SECONDS)
            if response.status_code != 206:
                raise requests.HTTPError(
                    f"Expected 206 Partial Content, got {response.status_code}"
                )
            if len(response.content) != end - start + 1:
                raise requests.HTTPError("Incomplete range response")
            return response.content
        except requests.RequestException as error:
            if attempt == config.HTTP_RETRIES:
                raise
            wait = 2**attempt
            logger.warning("Range %d-%d failed (%s); retrying in %ds", start, end, error, wait)
            time.sleep(wait)
    raise AssertionError("unreachable")


def iter_window_lines(data: bytes) -> Iterator[str]:
    """Decompress a window starting at its first zstd frame and yield text lines.

    The 4-byte frame marker can also appear by chance inside compressed data; if
    decompression fails right away, the next candidate position is tried. The last
    frame of a window is usually cut, so decompression stops at the first error and the
    caller must discard the last (incomplete) game.
    """
    position = data.find(ZSTD_MAGIC)
    while position != -1:
        reader = zstandard.ZstdDecompressor().stream_reader(
            io.BytesIO(data[position:]), read_size=_READ_SIZE, read_across_frames=True
        )
        text = io.TextIOWrapper(
            io.BufferedReader(reader, buffer_size=_READ_SIZE), encoding="utf-8", errors="replace"
        )
        produced = False
        try:
            for line in text:
                produced = True
                yield line
            return
        except zstandard.ZstdError:
            if produced:
                return
        position = data.find(ZSTD_MAGIC, position + 1)
