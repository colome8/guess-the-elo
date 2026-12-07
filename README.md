# Guess the Elo

Estimate the rating of each player from the moves of a single Lichess game.

> Work in progress.

## Data pipeline

Source: the [Lichess open database](https://database.lichess.org/) (CC0). Each monthly file is
~30 GB of compressed PGN (~95 million games), and the server serves each connection at well
under 1 MB/s, so downloading full months is not practical.

**Window sampling.** The files are compressed as a sequence of independent zstd frames of a few
MB each. The pipeline downloads 40 evenly spaced byte ranges per month (HTTP `Range` requests,
4 in parallel), jumps to the first frame inside each range and decompresses from there. This
reads ~6% of each file while covering every day of the month, with no local copy of the raw
data.

**Filters** (header checks run on every game; moves are only parsed for the games kept):

| Filter | Rule |
|---|---|
| Speed | blitz and rapid, using Lichess' `base + 40 x increment` rule |
| Termination | drop `Abandoned`, `Unterminated`, `Rules infraction` |
| Players | drop games involving a `BOT` account |
| Provisional ratings | drop games where a rating changed by more than 40 points |
| Clock | `%clk` annotations required; at least 20 half-moves |

**Stratified sampling.** A random sample would contain very few games at the extremes of the
rating scale. Games are grouped by speed and by 100-point bucket of the mean rating, and each
stratum has a quota. A pilot (4 windows) estimates the size of each stratum; a game is then
kept if a hash of its id falls below the stratum's acceptance probability. The sample is
deterministic, so an interrupted run resumes exactly where it stopped.

**Output.** One Parquet file per window with the moves (UCI), the clock and the Lichess
evaluation (when available) for every half-move, validated with `pandera`. Usernames are
stored only as anonymous hashes (used later to split the data by player).

```bash
pip install -e ".[dev]"
python -m src.data.ingest --month 2026-11 --limit 5000   # smoke test, ~1 minute
python -m src.data.ingest                                # full run (configured months)
pytest && ruff check .
```
