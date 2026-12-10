# Guess the Elo

[![CI](https://github.com/colome8/guess-the-elo/actions/workflows/ci.yml/badge.svg)](https://github.com/colome8/guess-the-elo/actions/workflows/ci.yml)

Estimate the rating of each player from the moves of a single Lichess game.

**Live demo: [guess-the-elo.streamlit.app](https://guess-the-elo.streamlit.app/)**: play
"Guess the Elo" against the model, analyze any Lichess game, or rate a player's latest games.
The served model (an ensemble of LightGBM, a GRU and a transformer over the moves, the clocks
and Stockfish evaluations) is off by 194.5 rating points on average for players it has never
seen.

![One round of Guess the Elo: step through a game, guess both ratings, then compare with the model and the actual ratings](docs/figures/app_demo.gif)

**Write-ups:** the [technical report](docs/REPORT.md) (data, models, results, leakage and error
analysis, related work) and a [plain-language guide](docs/BEGINNERS_GUIDE.md) for readers new to
chess ratings or machine learning.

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
# Optional, to train the neural networks on an NVIDIA GPU (they also run on CPU):
pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m src.data.ingest --month 2026-11 --limit 5000   # smoke test, ~1 minute
python -m src.data.ingest                                # full run (configured months)
pytest && ruff check .
```

## Evaluation setup

**Split by time and by player.** Training and validation games come from September and
October 2026; test games from November 2026. Many players appear in several games, and a
model could learn *who* plays instead of *how well*. So every player belongs to exactly one
set, and a game is used only if both players belong to the same set (`src/data/split.py`).
Players seen in a single period go there at no cost; players seen in several periods are
assigned by a hash of their id. This keeps no shared players between sets, at the price of
not using ~46% of the games (they are kept for the leakage experiment).

| Set | Games | Months |
|---|---|---|
| Train | 124,560 | 2026-09, 2026-10 |
| Validation | 8,501 | 2026-10 |
| Test | 56,981 | 2026-11 |

**No leakage by construction.** Every model reads its inputs through `src/models/inputs.py`,
which refuses the ratings, anything derived from them and player identity. Tests check this
and that no player is shared between sets.

**Metrics** (`src/evaluate.py`): MAE in rating points (main metric), RMSE, R², MAE per
200-point bucket and per time control, and the coverage and width of the 80% interval. The
test set is stratified, so every rating level weighs the same; a population-weighted MAE
describes a typical Lichess game.

### Results (test set)

| Model | MAE | RMSE | R² | 80% coverage | MAE (population) |
|---|---|---|---|---|---|
| Mean rating per time control | 439 | 521 | −0.02 | 82% | 275 |
| Linear regression (time control, game length) | 419 | 503 | 0.05 | 81% | 276 |
| LightGBM: opening + clocks | 291 | 370 | 0.49 | 77% | 265 |
| LightGBM: + engine move quality | 237 | 303 | 0.66 | 75% | 237 |
| LightGBM: + engine + game result | 237 | 302 | 0.66 | 76% | 236 |
| GRU over the moves: clocks, no engine | 232 | 303 | 0.66 | 77% | 231 |
| Transformer (ALiBi) over the moves: clocks, no engine | 234 | 309 | 0.64 | 77% | 238 |
| Ensemble, no engine (LightGBM + GRU + transformer) | 219 | 285 | 0.70 | 81% | 210 |
| GRU over the moves: + engine move quality | 206 | 266 | 0.74 | 78% | 210 |
| Transformer (ALiBi) over the moves: + engine move quality | 207 | 271 | 0.72 | 80% | 223 |
| **Ensemble + engine (LightGBM + GRU + transformer)** | **194.5** | **253** | **0.76** | **82%** | **201** |

The LightGBM models are quantile regressions (median and 10th/90th percentiles) on one row
per player, with the opponent's features alongside; hyperparameters are tuned with Optuna
on the validation set. Stockfish's view of move quality (5,000 nodes per position) is
worth ~54 points of MAE, while the game result adds almost nothing on top of it. All models
pull extreme ratings towards the middle (regression to the mean), which also leaves the
80% interval short at both ends. Details: [`notebooks/03_lgbm.ipynb`](notebooks/03_lgbm.ipynb).

The GRU models read the game half-move by half-move (move embedding, clock and, optionally,
Stockfish evaluation per half-move) with a bidirectional GRU, pool the states of each
player and predict the same three quantiles with the pinball loss. Reading the sequence
instead of aggregated features is worth ~31 points of MAE, and the GRU without the engine
already beats LightGBM with it. Details:
[`notebooks/04_sequence_models.ipynb`](notebooks/04_sequence_models.ipynb).

A small transformer (3 layers, 4 attention heads, warmup + cosine learning-rate schedule)
gets the same inputs. With learned position vectors it stays behind the GRU (218): the
position vectors never learn which moves are close. With **ALiBi** relative positions
(attention scores penalised by distance, a different slope per head) it ties with the GRU
(207), with heads that specialise in the opponent's replies, the player's own moves and the
whole game ([`notebooks/05_transformer.ipynb`](notebooks/05_transformer.ipynb)).

The app serves an **ensemble**: LightGBM, the GRU and the ALiBi transformer averaged with
weights chosen on validation (0.2 / 0.3 / 0.5). It has the best MAE and well-calibrated 80%
intervals, and costs ~60 ms per game on CPU on top of Stockfish (~0.4 s). The same blend
without engine inputs (MAE 219) is the fallback when Stockfish is not available. Two more
checks
([`notebooks/06_final_comparison.ipynb`](notebooks/06_final_comparison.ipynb)):

- **Leakage:** with the same games split at random instead of by player, the scores do not
  improve (LightGBM 238, GRU 209), and players with other games in train are not predicted
  better than new ones of the same rating. No model sees player ids, and most players have
  one or two games in the sample.
- **Moves seen:** on games cut after 10 moves the ensemble's MAE is 237; after 20 moves, 200;
  the rest of the game brings it down to 183 (games of 80+ half-moves).

```bash
python -m src.data.split                                       # build the split
python -m src.features.engine_eval                              # Stockfish, ~4 h on 14 cores
python -m src.features.build --part base
python -m src.features.build --part engine
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000   # in another terminal
python -m src.tune --model lgbm_no_engine --trials 40
python -m src.tune --model lgbm_engine --trials 40 --also lgbm_engine_outcome
python -m src.train --model baseline_mean baseline_linear lgbm_no_engine_tuned \
    lgbm_engine_tuned lgbm_engine_outcome_tuned                 # runs + traces to MLflow
python -m src.train --model gru_engine gru_engine_reg gru_engine_wide \
    gru_no_engine gru_no_engine_reg                             # ~1 h on an RTX 4060
python -m src.train --model transformer_engine transformer_engine_cosine \
    transformer_engine_large transformer_engine_alibi \
    transformer_no_engine transformer_no_engine_alibi           # ~1 h 45 min
python -m src.train --model ensemble_engine ensemble_no_engine  # after their members
python -m src.data.split --random-by-game                       # leakage experiment
python -m src.train --model lgbm_engine_tuned gru_engine_reg --split random_by_game
```

Runs and traces go to `http://localhost:5000`, experiment `1` by default; the standard
`MLFLOW_TRACKING_URI` and `MLFLOW_EXPERIMENT_ID` environment variables override them. Each
model produces a trace (`train_model` → `fit`, `evaluate_val`, `evaluate_test`) linked to
its run, with the learned parameters and the metrics of every step.

## App

[`app/`](app/) is a Streamlit app with three pages:

- **Guess the Elo**: 300 test games (players never seen in training), drawn evenly from 600
  to 2800, with the ensemble's saved test predictions. You step through the game with the
  clocks and a Stockfish evaluation bar (the same engine input the model gets), guess both
  ratings, and see how close you and the model were. Answers are stored without personal
  data (a random session id and the numbers) in a private Hugging Face dataset.
- **Analyze a game**: paste a Lichess link or a PGN. The game is checked against the training
  filters, Stockfish 19 evaluates every position at 5,000 nodes (as in training), and the
  page shows each player's estimate with its 80% interval and how it changes half-move by
  half-move.
- **Rate a player**: the latest rated blitz and rapid games of a Lichess user, each rated on
  its own and compared with the rating the player had then.

Games come from the [Lichess API](https://lichess.org/api) (one request at a time, a
`User-Agent` naming the app, clocks on, Lichess's own evaluations never requested).

**Deployment.** The app runs on Streamlit Community Cloud from `requirements.txt` (versions
pinned to those the models were pickled with, CPU-only PyTorch). The served models live in a
Hugging Face model repo and are downloaded at startup (`MODELS_REPO`); the official Stockfish
19 Linux build is downloaded on first use and checked against its SHA-256. The same app is
packaged as a [`Dockerfile`](Dockerfile) for any Docker host. It needs ~700 MB of RAM.

**Limits.** The model was trained on blitz and rapid games between players rated 600–2800,
so it cannot estimate beyond that range (a 3,000+ player comes out around 2,200), and other
time controls and variants are rejected. One game is a noisy sample: a single blunder can
move an estimate by hundreds of points, so the average over several games is steadier.

```bash
pip install -e ".[app]"
python -m src.quiz                      # bundle the quiz games (needs the test predictions)
streamlit run app/streamlit_app.py      # uses models/ and tools/stockfish/ locally
python deploy/hf_push.py --repo <user>/guess-the-elo-models    # publish the served models
```
