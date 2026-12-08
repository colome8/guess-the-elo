"""Ingest Lichess monthly databases into a stratified sample stored as Parquet.

Pipeline for each month:

1. Split the remote file into evenly spaced byte windows (see ``windows.py``).
2. Pilot: read a few windows and count the games of each stratum after filtering.
3. Main pass: for every window, filter the games, keep a stratified sample, replay the
   moves of the kept games and write one Parquet file per window. A window whose
   Parquet file already exists is skipped, so an interrupted run can be resumed.
4. Report how many games were read, rejected (by reason) and saved, and validate the
   result with pandera.

Usage::

    python -m src.data.ingest --month 2026-11 --limit 5000   # quick smoke test
    python -m src.data.ingest                                # all configured months
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path

import polars as pl
from tqdm import tqdm

from src import config
from src.data.filters import header_reject_reason, movetext_reject_reason, parse_time_control
from src.data.filters import speed_category as get_speed
from src.data.pgn import ParsedMoves, RawGame, iter_raw_games, parse_movetext
from src.data.sampling import acceptance_probabilities, is_sampled, rating_bucket, stratum_key
from src.data.schemas import GAMES_POLARS_SCHEMA, GamesSchema
from src.data.windows import fetch_range, iter_window_lines, remote_file_size, window_ranges

logger = logging.getLogger(__name__)

RangeFetcher = Callable[[int, int], bytes]


@dataclass
class Candidate:
    """A game that passed the cheap filters, with the fields needed for sampling."""

    game: RawGame
    game_id: str
    speed: str
    base_seconds: int
    increment_seconds: int
    white_elo: int
    black_elo: int

    @property
    def bucket(self) -> int:
        return rating_bucket(self.white_elo, self.black_elo)

    @property
    def stratum(self) -> str:
        return stratum_key(self.speed, self.bucket)


def player_id(username: str) -> str:
    """Anonymous, stable player identifier (usernames are case-insensitive on Lichess)."""
    return hashlib.blake2b(username.lower().encode(), digest_size=8).hexdigest()


def iter_candidates(games: Iterable[RawGame], stats: Counter) -> Iterator[Candidate]:
    """Apply the header and movetext filters, counting each rejection reason."""
    for game in games:
        stats["read"] += 1
        reason = header_reject_reason(game.headers) or movetext_reject_reason(game.movetext)
        if reason is not None:
            stats[f"rejected_{reason}"] += 1
            continue
        base, increment = parse_time_control(game.headers["TimeControl"])  # type: ignore[misc]
        yield Candidate(
            game=game,
            game_id=game.headers.get("Site", "").rsplit("/", 1)[-1],
            speed=get_speed(base, increment),
            base_seconds=base,
            increment_seconds=increment,
            white_elo=int(game.headers["WhiteElo"]),
            black_elo=int(game.headers["BlackElo"]),
        )


def count_strata(games: Iterable[RawGame], stats: Counter) -> Counter:
    """Number of games per stratum that pass the filters (used by the pilot)."""
    return Counter(candidate.stratum for candidate in iter_candidates(games, stats))


def _parse_utc(headers: Mapping[str, str]) -> datetime | None:
    try:
        return datetime.strptime(f"{headers['UTCDate']} {headers['UTCTime']}", "%Y.%m.%d %H:%M:%S")
    except (KeyError, ValueError):
        return None


def build_row(candidate: Candidate, moves: ParsedMoves, month: str, probability: float) -> dict:
    """One output row. Usernames are hashed; rating differences and titles are dropped."""
    headers = candidate.game.headers
    return {
        "game_id": candidate.game_id,
        "month": month,
        "utc_datetime": _parse_utc(headers),
        "speed": candidate.speed,
        "base_seconds": candidate.base_seconds,
        "increment_seconds": candidate.increment_seconds,
        "eco": headers.get("ECO"),
        "opening": headers.get("Opening"),
        "result": headers.get("Result"),
        "termination": headers.get("Termination"),
        "white_id": player_id(headers.get("White", "")),
        "black_id": player_id(headers.get("Black", "")),
        "white_elo": candidate.white_elo,
        "black_elo": candidate.black_elo,
        "rating_bucket": candidate.bucket,
        "sample_prob": probability,
        "num_plies": len(moves.uci),
        "moves_uci": moves.uci,
        "clocks": moves.clocks,
        "evals_cp": moves.evals,
        "has_eval": any(value is not None for value in moves.evals),
    }


def sample_rows(
    games: Iterable[RawGame], probabilities: Mapping[str, float], month: str, stats: Counter
) -> list[dict]:
    """Filter, sample and parse the games of one window."""
    rows = []
    for candidate in iter_candidates(games, stats):
        probability = probabilities.get(candidate.stratum, 1.0)
        if not is_sampled(candidate.game_id, probability):
            stats["not_sampled"] += 1
            continue
        try:
            moves = parse_movetext(candidate.game.movetext)
        except ValueError:
            stats["rejected_parse_error"] += 1
            continue
        if len(moves.uci) < config.MIN_PLIES:
            stats["rejected_too_short"] += 1
            continue
        rows.append(build_row(candidate, moves, month, probability))
        stats["saved"] += 1
    return rows


def _spaced_indices(n_total: int, n_selected: int) -> list[int]:
    """``n_selected`` indices spread evenly over ``range(n_total)``."""
    n_selected = min(n_selected, n_total)
    return [round(i * n_total / n_selected) for i in range(n_selected)]


def _window_path(month_dir: Path, index: int) -> Path:
    return month_dir / f"window_{index:03d}.parquet"


def _write_window(month_dir: Path, index: int, rows: list[dict], stats: Counter) -> None:
    """Write the stats, then the Parquet file atomically (its presence marks the window done)."""
    stats_path = month_dir / f"window_{index:03d}.json"
    stats_path.write_text(json.dumps(dict(stats), indent=2))
    path = _window_path(month_dir, index)
    tmp_path = path.with_suffix(".parquet.tmp")
    pl.DataFrame(rows, schema=GAMES_POLARS_SCHEMA).write_parquet(tmp_path)
    tmp_path.replace(path)


def ingest_month(
    month: str,
    out_dir: Path = config.PROCESSED_DIR,
    n_windows: int = config.N_WINDOWS,
    window_bytes: int = config.WINDOW_BYTES,
    n_pilot_windows: int = config.N_PILOT_WINDOWS,
    n_connections: int = config.N_CONNECTIONS,
    quota: int = config.QUOTA_PER_STRATUM,
    limit: int | None = None,
    fetch: RangeFetcher | None = None,
    file_size: int | None = None,
) -> Path:
    """Ingest one month and return the directory with its Parquet files.

    ``limit`` caps the games read per window (smoke tests). ``fetch`` and ``file_size``
    can be injected to run the pipeline on local data in tests.
    """
    url = config.LICHESS_URL_TEMPLATE.format(month=month)
    fetch = fetch or partial(fetch_range, url)
    file_size = file_size or remote_file_size(url)
    ranges = window_ranges(file_size, n_windows, window_bytes)
    month_dir = out_dir / (month if limit is None else f"{month}_limit{limit}")
    month_dir.mkdir(parents=True, exist_ok=True)

    def download(index: int) -> tuple[int, bytes]:
        start, end = ranges[index]
        return index, fetch(start, end)

    def games_in(index: int, data: bytes) -> Iterator[RawGame]:
        # The last window ends at the end of the file, so its last game is complete.
        is_last = ranges[index][1] >= file_size - 1
        games = iter_raw_games(iter_window_lines(data), drop_last=not is_last)
        return itertools.islice(games, limit) if limit is not None else games

    # 1) Pilot: estimate how many games each stratum has.
    pilot_path = month_dir / "pilot.json"
    cached: dict[int, bytes] = {}  # pilot windows are reused in the main pass
    if pilot_path.exists():
        pilot = json.loads(pilot_path.read_text())
    else:
        counts, stats = Counter(), Counter()
        indices = _spaced_indices(n_windows, n_pilot_windows)
        with ThreadPoolExecutor(n_connections) as executor:
            downloads = executor.map(download, indices)
            for index, data in tqdm(downloads, total=len(indices), desc=f"{month} pilot"):
                cached[index] = data
                counts.update(count_strata(games_in(index, data), stats))
        pilot = {"windows": indices, "stratum_counts": dict(counts), "stats": dict(stats)}
        pilot_path.write_text(json.dumps(pilot, indent=2))

    scale = n_windows / len(pilot["windows"])
    probabilities = acceptance_probabilities(pilot["stratum_counts"], scale, quota)

    # 2) Main pass over the windows not processed yet.
    pending = [i for i in range(n_windows) if not _window_path(month_dir, i).exists()]
    to_download = [i for i in pending if i not in cached]
    with ThreadPoolExecutor(n_connections) as executor:
        downloads = executor.map(download, to_download)
        reused = [(i, cached.pop(i)) for i in pending if i in cached]
        windows = itertools.chain(reused, downloads)
        for index, data in tqdm(windows, total=len(pending), desc=f"{month} windows"):
            stats = Counter()
            rows = sample_rows(games_in(index, data), probabilities, month, stats)
            _write_window(month_dir, index, rows, stats)

    return month_dir


def load_month(month_dir: Path) -> tuple[pl.DataFrame, Counter]:
    """Read and validate all the windows of a month, and add up their filter stats."""
    stats: Counter = Counter()
    for stats_path in sorted(month_dir.glob("window_*.json")):
        stats.update(json.loads(stats_path.read_text()))
    games = pl.read_parquet(sorted(month_dir.glob("window_*.parquet")))
    GamesSchema.validate(games)
    return games, stats


def format_report(stats: Mapping[str, int]) -> str:
    """Human-readable filtering log."""
    read = stats.get("read", 0) or 1
    lines = [f"{'step':<34}{'games':>12}{'share':>9}"]
    for key in sorted(stats, key=lambda k: (k != "read", k == "saved", -stats[k])):
        lines.append(f"{key:<34}{stats[key]:>12,}{stats[key] / read:>9.1%}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--month", nargs="+", default=config.TRAIN_VAL_MONTHS + config.TEST_MONTHS,
        help="Months to ingest (YYYY-MM).",
    )
    parser.add_argument("--limit", type=int, help="Read at most N games (smoke test).")
    parser.add_argument("--windows", type=int, default=config.N_WINDOWS)
    parser.add_argument("--workers", type=int, default=config.N_CONNECTIONS)
    parser.add_argument("--out", type=Path, default=config.PROCESSED_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    for month in args.month:
        if args.limit is not None:
            # Smoke test: one small window at the start of the file.
            window_bytes = min(config.WINDOW_BYTES, max(8 * 1024 * 1024, args.limit * 500))
            month_dir = ingest_month(
                month, args.out, n_windows=1, window_bytes=window_bytes, n_pilot_windows=1,
                n_connections=1, limit=args.limit,
            )
        else:
            month_dir = ingest_month(
                month, args.out, n_windows=args.windows, n_connections=args.workers
            )
        games, stats = load_month(month_dir)
        logger.info("Month %s -> %s\n%s", month, month_dir, format_report(stats))
        eval_share = 100 * games["has_eval"].mean()
        logger.info("Saved %d games (%.1f%% with %%eval)", len(games), eval_share)


if __name__ == "__main__":
    main()
