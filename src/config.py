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
# Hugging Face model repo holding the served models (models/ is not versioned). When set, a
# missing models/<name>.pkl is downloaded from it, e.g. MODELS_REPO=<user>/guess-the-elo-models.
MODELS_REPO = os.environ.get("MODELS_REPO")
SPLITS_PATH = PROCESSED_DIR / "splits.parquet"
# Leakage experiment only (PLAN 5.2): the same games and set sizes, assigned at random by
# game, so the same player can be in train and test. Never used to choose a model.
RANDOM_SPLITS_PATH = PROCESSED_DIR / "splits_random_by_game.parquet"
PREDICTIONS_DIR = DATA_DIR / "predictions"
CONFIGS_DIR = ROOT_DIR / "configs"
# MLflow tracking server for runs and traces. Start it locally with
#   mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
# The standard MLFLOW_TRACKING_URI / MLFLOW_EXPERIMENT_ID environment variables take precedence
# (e.g. on Colab). The experiment must already exist: it is never created implicitly.
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_ID = os.environ.get("MLFLOW_EXPERIMENT_ID", "1")

# --- Data source (Lichess open database, CC0) ---------------------------------------------------
LICHESS_URL_TEMPLATE = (
    "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
)

# Months used for each split. The test month is strictly later than the training months
# (time-based split; the player-based split is applied on top of this in Phase 3).
TRAIN_VAL_MONTHS = ["2026-09", "2026-10"]
TEST_MONTHS = ["2026-11"]
VAL_MONTHS = ["2026-10"]  # validation games come from the latest training month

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

# --- Train / validation / test split -------------------------------------------------------------
# Split by time *and* by player: no player of the test set appears in training or validation,
# and no validation player appears in training. Players seen in only one period go there at no
# cost; players seen in several periods are assigned with a deterministic hash of their id.
SPLIT_TEST_FRACTION = 0.3  # players of the test month who also played earlier -> test
SPLIT_VAL_FRACTION = 0.3  # remaining players of the validation month -> validation

# --- Engine (Stockfish) -------------------------------------------------------------------------
# Official Stockfish 19 build for Linux x86-64, downloaded by the deployed app on first use
# (features.engine.ensure_stockfish) and checked against its SHA-256. The Dockerfile pins the
# same file. Training used the Windows build of the same release.
STOCKFISH_URL = (
    "https://github.com/official-stockfish/Stockfish/releases/download/sf_19/"
    "stockfish-linux-x86-64-universal.tar.gz"
)
STOCKFISH_SHA256 = "9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f"
STOCKFISH_ARCHIVE_MEMBER = "stockfish/stockfish-linux-x86-64-universal"
# Path to the Stockfish binary; override with the STOCKFISH_PATH environment variable.
_DEFAULT_STOCKFISH = (
    ROOT_DIR / "tools" / "stockfish" / "stockfish" / "stockfish-windows-x86-64-universal.exe"
    if os.name == "nt"
    else Path.home() / ".cache" / "guess-the-elo" / "stockfish-linux-x86-64-universal"
)
STOCKFISH_PATH = Path(os.environ.get("STOCKFISH_PATH", _DEFAULT_STOCKFISH))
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

# --- Models -------------------------------------------------------------------------------------
# LightGBM threads (0 = all cores). Lower it while Stockfish is using the CPU.
LGBM_NUM_THREADS = int(os.environ.get("LGBM_NUM_THREADS", "0"))
# Model served by the app (a config name in configs/, saved as models/<name>.pkl): the
# ensemble of LightGBM, the GRU and the ALiBi transformer, with Stockfish inputs (test MAE
# 194.5; best single model 205.8). It needs Stockfish at ENGINE_NODES nodes per position
# (~0.4 s per game on one core; the three models add ~60 ms on CPU). FALLBACK_MODEL is the
# same blend without engine inputs, served when Stockfish is missing.
MAIN_MODEL = "ensemble_engine"
FALLBACK_MODEL = "ensemble_no_engine"

# --- App ----------------------------------------------------------------------------------------
# "Guess the Elo" quiz: test games (never seen in training) with the served model's saved test
# predictions, bundled with the app so the quiz needs neither Stockfish nor the data folder.
QUIZ_PATH = ROOT_DIR / "app" / "assets" / "quiz_games.parquet"
QUIZ_GAMES = 300
# Quiz answers are appended as JSON lines here; on Hugging Face Spaces they are also pushed
# to the private dataset named by ANSWERS_REPO (needs an HF_TOKEN secret with write access).
ANSWERS_DIR = Path(os.environ.get("ANSWERS_DIR", DATA_DIR / "answers"))
ANSWERS_REPO = os.environ.get("ANSWERS_REPO")
ANSWERS_PUSH_MINUTES = 10

# Lichess API (https://lichess.org/api). Every request must carry a User-Agent naming the
# application; only one request at a time, and a 429 answer means waiting about a minute.
LICHESS_API_URL = "https://lichess.org"
LICHESS_USER_AGENT = "guess-the-elo (https://guess-the-elo.streamlit.app)"
LICHESS_TIMEOUT_SECONDS = 20
# User page: how many of the user's latest rated blitz/rapid games to rate (Stockfish takes
# about a second per game on one core).
USER_GAMES_DEFAULT = 10
USER_GAMES_MAX = 30

# Sequence models read at most this many half-moves per game (99% of the games fit; longer
# games keep their beginning).
SEQ_MAX_PLIES = 160

# --- Leakage rules ------------------------------------------------------------------------------
TARGET_COLUMNS = ["white_elo", "black_elo"]

# The result and the way the game ended are visible in a game, so they are not leakage, but
# models are trained without them by default and their value is measured as a separate
# experiment (they make "who won" too easy to exploit instead of "how well they played").
OUTCOME_COLUMNS = ["result", "termination", "score"]  # score = points of the player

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
