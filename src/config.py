"""Project-wide configuration: paths, data source, filters, sampling and leakage rules.

Every tunable value used by the data pipeline lives here so that experiments are
reproducible and decisions are documented in one place.
"""

import os
from pathlib import Path

SEED = 42

# --- Paths -----------------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
INTERIM_DIR = DATA_DIR / "interim"
FIGURES_DIR = ROOT_DIR / "docs" / "figures"
MODELS_DIR = ROOT_DIR / "models"

# --- Data source (Lichess open database, CC0) ---------------------------------------------------
LICHESS_URL_TEMPLATE = (
    "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
)

# Months used for each split. The test month is strictly later than the training months
# (time-based split; the player-based split is applied on top of this in Phase 3).
TRAIN_VAL_MONTHS = ["2026-09", "2026-10"]
TEST_MONTHS = ["2026-11"]

# --- Window sampling ----------------------------------------------------------------------------
# Lichess files are made of independent zstd frames (~5 MB each), so we can download
# evenly spaced byte ranges ("windows") with HTTP Range requests and decompress each one
# on its own, instead of streaming the full ~30 GB file.
N_WINDOWS = 40
WINDOW_BYTES = 50 * 1024 * 1024
N_CONNECTIONS = 4  # parallel downloads; Lichess throttles each connection to ~0.2-0.4 MB/s
N_PILOT_WINDOWS = 4  # windows used to estimate how many games fall in each stratum
HTTP_TIMEOUT_SECONDS = 120
HTTP_RETRIES = 5

# --- Filters ------------------------------------------------------------------------------------
# Lichess speed categories use the estimated game duration: base + 40 * increment (seconds).
SPEED_LIMITS_SECONDS = {
    "ultrabullet": 30,
    "bullet": 180,
    "blitz": 480,
    "rapid": 1500,
}  # anything >= 1500 s is "classical"
ALLOWED_SPEEDS = ("blitz", "rapid")

EXCLUDED_TERMINATIONS = ("Abandoned", "Unterminated", "Rules infraction")
EXCLUDED_TITLES = ("BOT",)

MIN_PLIES = 20  # half-moves (10 moves per player)

# Lichess does not mark provisional ratings in the PGN. Players with a provisional
# (very uncertain) rating get large rating changes after each game, so we drop games where
# either player's rating moved by more than this many points. Used only as a filter, never
# as a model input.
MAX_ABS_RATING_DIFF = 40

# --- Stratified sampling ------------------------------------------------------------------------
# Strata = speed x 100-point bucket of the mean rating of both players.
RATING_MIN = 600
RATING_MAX = 2800  # exclusive upper bound of the last bucket
RATING_BUCKET_SIZE = 100
QUOTA_PER_STRATUM = 3000  # target games per stratum and month

# --- Engine (Stockfish) -------------------------------------------------------------------------
# Path to the Stockfish binary; override with the STOCKFISH_PATH environment variable.
STOCKFISH_PATH = Path(
    os.environ.get(
        "STOCKFISH_PATH",
        ROOT_DIR / "tools" / "stockfish" / "stockfish" / "stockfish-windows-x86-64-universal.exe",
    )
)
ENGINE_HASH_MB = 16
ENGINE_PROCESSES = max(1, (os.cpu_count() or 2) - 2)  # one single-threaded engine per process
EVAL_CLIP_CP = 1000  # evaluations are clipped to +-10 pawns before computing move losses
# Node limit per position, the same for training and for the app (chosen in notebooks/01_eda).
ENGINE_NODES = 5_000
# Node limits compared in the engine benchmark; the largest is the "ground truth".
BENCHMARK_NODES = [5_000, 20_000, 100_000]
BENCHMARK_REFERENCE_NODES = 1_000_000
BENCHMARK_GAMES_PER_STRATUM = 45  # ~2,000 games in total
BENCHMARK_REFERENCE_GAMES = 300

# Lichess-style move classification by the drop in winning chances (scale -1..1).
INACCURACY_THRESHOLD = 0.1
MISTAKE_THRESHOLD = 0.2
BLUNDER_THRESHOLD = 0.3

# --- Leakage rules ------------------------------------------------------------------------------
TARGET_COLUMNS = ["white_elo", "black_elo"]

# Columns that must never be used as model inputs: the targets themselves, anything derived
# from the ratings, and player identity (kept only to split the data by player).
FORBIDDEN_COLUMNS = [
    *TARGET_COLUMNS,
    "WhiteElo",
    "BlackElo",
    "WhiteRatingDiff",
    "BlackRatingDiff",
    "White",
    "Black",
    "WhiteTitle",
    "BlackTitle",
    "white_id",
    "black_id",
    "rating_bucket",
    "sample_prob",
    # Whether Lichess has an engine analysis depends strongly on the rating (~8% of games
    # around 1500 vs. ~90% above 2500), so its presence and values would leak the target.
    # Engine features are computed with our own Stockfish for every game instead.
    "has_eval",
    "evals_cp",
]
