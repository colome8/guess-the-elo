# Guess the Elo: technical report

Estimating each player's Lichess rating from the moves and clocks of a single game.

**Live demo:** [guess-the-elo.streamlit.app](https://guess-the-elo.streamlit.app/) ·
**Code:** this repository · **Served models:**
[colome84/guess-the-elo-models](https://huggingface.co/colome84/guess-the-elo-models)

## Summary

- **Task.** Given one rated blitz or rapid game from Lichess (moves, clock after every move,
  time control), predict the rating of White and of Black, with an 80% interval. Ratings,
  rating changes, names and titles are never model inputs.
- **Data.** 232,473 games sampled from the Lichess open database (September–November 2026),
  stratified by speed and 100-point rating bucket so that 600 and 2700 players are as well
  represented as 1500 players.
- **Evaluation.** Split by time (test month after the training months) and by player (no
  player in more than one set). Main metric: MAE in rating points on the test set.
- **Result.** An ensemble of a LightGBM model on hand-crafted features, a bidirectional GRU
  and a small transformer over the move sequence reaches a **test MAE of 194.5** (R² 0.76),
  against 439 for the mean-per-time-control baseline. Its 80% interval contains the true
  rating 81.9% of the time.
- **What matters.** Stockfish's view of move quality is the strongest signal (~54 MAE points
  for LightGBM); reading the game as a sequence instead of aggregates is worth another ~31;
  the game result adds almost nothing. Most of the information arrives in the first 20 moves.
- **Leakage check.** A random split by game gives the same scores as the split by player:
  no measurable inflation in this setting, which is now measured rather than assumed.

## Contents

1. [Problem](#1-problem)
2. [Data](#2-data)
3. [Exploratory analysis](#3-exploratory-analysis)
4. [Engine evaluation](#4-engine-evaluation)
5. [Evaluation setup](#5-evaluation-setup)
6. [Models](#6-models)
7. [Results](#7-results)
8. [Further analysis](#8-further-analysis)
9. [Human vs. model](#9-human-vs-model)
10. [Serving and deployment](#10-serving-and-deployment)
11. [Engineering](#11-engineering)
12. [Limitations and future work](#12-limitations-and-future-work)
13. [Related work](#13-related-work)

---

## 1. Problem

A Lichess rating (Glicko-2) is built from **results** over many games: who you beat and whom
you lost to. This project estimates skill from **how one game was played**: which moves,
how accurate they were, how the clock was used. The two are related but different:

- Elo/Glicko needs many games and says nothing about a single one; this model gives an
  estimate from one game, with an interval that reflects how little one game tells.
- Lichess pairs players of similar rating, so the result of one game is close to a coin flip
  and carries little information about the absolute level. The quality of play does.

It is a regression problem with two targets per game (White and Black). Each model predicts
three quantiles (10th, 50th, 90th percentile) of each player's rating; the median is the point
estimate and the outer quantiles form an 80% interval.

**Scope.** Standard chess, rated blitz and rapid (Lichess' `base + 40 × increment` rule),
human players, games of at least 20 half-moves with clock annotations.

---

## 2. Data

**Source.** The [Lichess open database](https://database.lichess.org/) (CC0): every rated
game played on Lichess, one file per month, ~30 GB of zstd-compressed PGN (~95 million games)
each. Training and validation use 2026-09 and 2026-10; the test set uses 2026-11.

**Streaming ingestion, no local copy.** Downloading full months is impractical (the server
serves each connection at well under 1 MB/s). The files are a sequence of independent zstd
frames of a few MB, so the pipeline (`src/data/windows.py`, `src/data/ingest.py`):

1. requests 40 evenly spaced byte ranges per month over HTTP (`Range`, 4 in parallel);
2. jumps to the first zstd frame inside each range (its 4-byte magic number) and decompresses
   from there, starting at the next complete game;
3. checks headers first and parses moves only for the games it keeps;
4. writes Parquet in batches, validated with `pandera`.

This reads ~6% of each file while covering every day of the month. Every data script takes
`--limit N` for quick runs.

**Filters.**

| Filter | Rule | Why |
|---|---|---|
| Speed | blitz and rapid | bullet is mostly reflexes; classical is rare |
| Termination | drop `Abandoned`, `Unterminated`, `Rules infraction` | not a played game |
| Players | drop games with a `BOT` account | not human |
| Provisional ratings | drop games where a rating changed by more than 40 | the label is unreliable |
| Clock | `%clk` annotations required | clock use is a key signal |
| Length | at least 20 half-moves | too little information otherwise |

**Stratified sampling.** At random, nearly all games would be 1200–1900. Games are grouped
by speed × 100-point bucket of the mean rating, with a quota of 3,000 games per stratum and
month. A pilot run estimates each stratum's size; a game is then kept if a hash of its id
falls below the stratum's acceptance probability. The sample is deterministic (an interrupted
run resumes exactly) and each game stores its sampling probability, from which a
**population-weighted MAE** (weights `1 / sample_prob`) describes a typical Lichess game.

**Privacy.** Usernames are stored only as hashes, used to split by player. The forbidden
columns (`WhiteElo`, `BlackElo`, `*RatingDiff`, names, titles) are listed in `src/config.py`.

---

## 3. Exploratory analysis

[`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb), on the 232,473 sampled games. Each
finding led to a decision:

| Finding | Decision |
|---|---|
| Blitz is 75% of games (median 1640), rapid 25% (median 1506) | speed is a feature and a stratum |
| Stronger players play longer games: median 53 half-moves at 700, 79 at 2700; 2% exceed 150 | game length as a feature; sequences cut at 160 half-moves |
| Players rated 700 spend ~3× more time on the opening than players rated 2500 | clock features per game phase |
| 5,000 engine nodes correlate ~0.97 with 1M nodes, with the same relation to rating | 5,000 nodes for training and serving |
| The Sicilian goes from 2% to 18% of games as rating rises | the opening (ECO code) is a feature |
| Median rating gap between opponents is 31 (90th percentile 119) | the opponent's play is a feature |
| 270,071 players: 68% with one game, up to 125; 40,633 in both training months | split by player |
| Lichess' own `%eval` exists for 11.7% of games only (games someone analysed) | not used; our own engine pass instead |
| Berserk in 1.3% of games | kept as a minor feature |

![Rating distribution of the sample](figures/01_rating_distribution.png)

![Game length by rating](figures/02_game_length.png)

![Clock use by rating](figures/03_clock_usage.png)

![Openings by rating](figures/05_openings.png)

![Rating gap between opponents](figures/06_rating_difference.png)

![Games per player](figures/07_games_per_player.png)

![Coverage of Lichess evaluations](figures/08_eval_coverage.png)

---

## 4. Engine evaluation

Every position of every game is evaluated with **Stockfish 19** at a fixed **5,000 nodes**
per position (`src/features/engine_eval.py`): deterministic, and cheap enough to repeat at
serving time (~0.4 s per game). The full sample took ~4 hours on 14 single-threaded engine
processes.

![Engine accuracy vs. node budget](figures/04_engine_accuracy.png)

From the evaluations before and after each move (clipped to ±10 pawns):

- **Centipawn loss** of the move, and its average per player (**ACPL**).
- **Winning chances**, `2 / (1 + exp(-0.00368208 · cp)) − 1` (the formula Lichess uses), and
  the drop caused by each move. A 200-centipawn slip matters when the position is level and
  not when one side is 10 pawns up; the drop in winning chances captures this.
- Moves classified as good, inaccuracy, mistake or blunder from that drop.

Every model exists **with and without** engine inputs, to measure the engine's value and to
keep a fallback when Stockfish is unavailable.

---

## 5. Evaluation setup

### Split by time and by player

A model could learn *who* is playing (openings, tempo) and recall their rating, instead of
learning *how well* they play; and in use it always predicts games played later than its
training data. So (`src/data/split.py`):

- train and validation come from 2026-09/10, test from 2026-11;
- each player belongs to exactly one set (30% of players to test, 30% to validation, by a
  hash of their id); a game is used only if both players belong to the same set.

| Set | Games | Months |
|---|---|---|
| Train | 124,560 | 2026-09, 2026-10 |
| Validation | 8,501 | 2026-10 |
| Test | 56,981 | 2026-11 |
| Unused (players from different sets) | 46% | kept for the leakage experiment |

Every model reads its inputs through `src/models/inputs.py`, which refuses forbidden columns.
Tests check that gate and that no player is shared between sets.

### Metrics

- **MAE** in rating points (main metric): directly readable, robust to the few extreme cases.
- RMSE, **R²**, MAE per 200-point bucket and per time control.
- **Coverage** of the 80% interval (share of true ratings between the 10th and 90th
  percentile predictions; 80% is ideal) and its width.
- **Population-weighted MAE** (`1 / sample_prob`), for a typical Lichess game.

Hyperparameters, early stopping and ensemble weights are chosen on validation; the test set
is used once per model. Seeds are fixed (42) and every run is logged to MLflow.

---

## 6. Models

### Baselines

- Mean rating per time control: MAE 439.
- Linear regression on time control and game length: MAE 419.

### LightGBM on hand-crafted features

One row per player per game ([`notebooks/03_lgbm.ipynb`](../notebooks/03_lgbm.ipynb)):

| Group | Features |
|---|---|
| Game | speed, base time, increment, number of half-moves, colour |
| Opening | ECO code (categorical) |
| Clock | mean and std of move time, opening time, clock used, minimum clock, time trouble, berserk, move time per phase |
| Engine | ACPL (overall and per phase), mean drop in winning chances, rate of good moves, inaccuracies, mistakes and blunders, blunder rate with and without time on the clock |
| Opponent | the clock and engine features of the opponent (`opp_*`) |
| Outcome (optional) | score, termination |

Three quantile regressions (`objective="quantile"`, α = 0.1 / 0.5 / 0.9), early stopping on
validation, and hyperparameters (learning rate, leaves, minimum leaf size, feature and
bagging fractions, L2) tuned with **Optuna** on validation MAE (40 trials).

**SHAP.** The most important features are the opponent's ACPL in the opening, the ECO code,
the base time, the player's own opening ACPL, the overall ACPL and the regularity of move
times. The opponent's accuracy ranks first because Lichess pairs players of similar strength:
it is a second measurement of the player's level.

![SHAP importance](figures/13_shap_importance.png)

![SHAP dependence](figures/14_shap_dependence.png)

### Sequence models: shared design

([`notebooks/04_sequence_models.ipynb`](../notebooks/04_sequence_models.ipynb),
`src/models/dataset.py`, `src/models/sequence.py`.) A batch of 256 games becomes:

| Tensor | Shape | Content |
|---|---|---|
| moves | (256, 160) | move ids (UCI); vocabulary of 1,925 moves built on train, 0 = padding, 1 = unknown |
| plies | (256, 160, 8) | per half-move: is Black, progress, time spent, clock left, berserk, and with the engine: winning chances before, their drop, centipawn loss |
| context | (256, 3) | is rapid, base minutes, increment |

Each half-move is a 64-dimensional move embedding concatenated with its features and
projected to the model width. After the sequence encoder, the states of White's half-moves
(even positions) and Black's (odd positions) are **pooled** separately (mean and max, padding
masked). A small head takes `[own summary, opponent's summary, own colour, time control]`
and outputs the three quantiles. Training minimises the **pinball loss**
(for quantile q, under-predicting by e costs q·e, over-predicting costs (1 − q)·e) with AdamW,
batch 256, gradient clipping at 1.0, early stopping on validation loss. Code runs on CPU and
GPU; the five GRU variants trained in about an hour on an RTX 4060, the six transformer
variants in about 1 h 45 min.

### GRU

Bidirectional GRU, 2 layers, hidden size 128, dropout 0.3, weight decay 1e-3, learning rate
1e-3 (`configs/gru_engine_reg.yaml`). Early stopping chose epoch 9.

![GRU learning curve](figures/15_gru_learning_curve.png)

Permutation importance on the test set (MAE increase when one input is shuffled across
games): engine features +148, move identities +133, time control +17, clock features +10.
The learned move embeddings do not group "similar" moves: nearest neighbours are no closer
than random pairs (median cosine similarity 0.41 for both).

### Transformer

3 encoder layers, model width 128, 4 heads, feed-forward 256, dropout 0.1, weight decay 0.01
([`notebooks/05_transformer.ipynb`](../notebooks/05_transformer.ipynb)). The learning rate
warms up linearly for one epoch and then follows a cosine to zero at epoch 20; the best
validation epoch is kept.

![Learning-rate schedule](figures/19_transformer_learning_rate.png)

Two ways to give attention the order of the moves:

- **Learned position embeddings** (test MAE 218): the position vectors stay close to their
  random initialisation and never learn which moves are near each other.
- **ALiBi** (test MAE 207): each head subtracts `slope × distance` from its attention scores,
  with slopes 1/4, 1/16, 1/64 and 1/256. The heads specialise: the steepest is local (405×
  more attention to the adjacent half-move than to distant ones), the second attends to even
  distances (the same player's moves), the last two read the whole game.

![ALiBi attention by distance](figures/25_alibi_attention_by_distance.png)

Attention concentrates on what follows a mistake (whether and how the opponent exploits it):

![Attention in one game](figures/20_attention_one_game.png)

![Attention by move quality](figures/21_attention_by_move_quality.png)

### Ensemble

The quantiles of LightGBM, the GRU and the ALiBi transformer are averaged with weights chosen
by grid search (step 0.1) on validation: **0.2 / 0.3 / 0.5** (validation MAE 195.9).
`ensemble_engine` is the served model; `ensemble_no_engine` is the fallback.

---

## 7. Results

Test set, 56,981 games, players never seen in training.

| Model | MAE | RMSE | R² | 80% coverage | MAE (population) |
|---|---|---|---|---|---|
| Mean rating per time control | 439 | 521 | −0.02 | 82% | 275 |
| Linear regression | 419 | 503 | 0.05 | 81% | 276 |
| LightGBM: opening + clocks | 291 | 370 | 0.49 | 77% | 265 |
| LightGBM: + engine | 237 | 303 | 0.66 | 75% | 237 |
| LightGBM: + engine + result | 237 | 302 | 0.66 | 76% | 236 |
| GRU: no engine | 232 | 303 | 0.66 | 77% | 231 |
| Transformer (ALiBi): no engine | 234 | 309 | 0.64 | 77% | 238 |
| Ensemble: no engine | 219 | 285 | 0.70 | 81% | 210 |
| GRU: + engine | 206 | 266 | 0.74 | 78% | 210 |
| Transformer (ALiBi): + engine | 207 | 271 | 0.72 | 80% | 223 |
| **Ensemble: + engine** | **194.5** | **253** | **0.76** | **82%** | **201** |

What the table says:

- **Engine evaluations** are the strongest single input: −54 MAE for LightGBM, −26 for the
  GRU, −25 for the ensemble.
- **Sequence over aggregates:** the GRU without the engine (232) already beats LightGBM with it
  (237). The gain over LightGBM is ~31 points at every game length, so it does not come only
  from long games.
- **Tuning** LightGBM with Optuna was worth ~3 points; the **game result** ~1.
- **GRU and transformer tie** (206 vs. 207) but err differently, so the ensemble gains ~12.
- **Calibration:** the ensemble's 80% interval covers 81.9% of true ratings.

![Gain of the GRU over LightGBM by game length](figures/18_gain_by_game_length.png)

**Regression to the mean.** Every model pulls extreme ratings towards the middle (LightGBM:
+232 at 600, −316 at 2600): with the evidence of one game, a cautious estimate is optimal for
MAE. The ensemble narrows but does not remove this, and the 80% interval is too short at both
ends.

![Error by rating, final models](figures/22_final_error_by_rating.png)

![Predicted vs. true rating (LightGBM)](figures/11_predicted_vs_true.png)

---

## 8. Further analysis

### Leakage experiment

The unused games allow a second, naive split: at random by game, so players can appear in
both train and test. Trained the same way:

| Model | Split by player | Random split |
|---|---|---|
| LightGBM + engine | 237 | 238.4 |
| GRU + engine | 206 | 209.1 |

In the random split's test set, 33.6% of rows belong to players with games in train; their
error is the same as for unseen players of the same rating (difference −0.1). With no player
ids among the inputs and most players having one or two games, the models do not learn to
recognise players. The split by player remains the honest protocol; the experiment shows the
reported numbers are not inflated.

![Seen vs. unseen players](figures/23_leakage_seen_players.png)

### How many moves are needed

Games cut after N half-moves and scored with the ensemble (games of 80+ half-moves):

| Moves seen | MAE |
|---|---|
| 10 moves (20 half-moves) | 237 |
| 20 moves | 200 |
| 30 moves | 190 |
| 40 moves | 186 |
| whole game | 183 |

![Error vs. moves seen](figures/24_error_vs_moves_seen.png)

### Error analysis

- **Rating gap.** The models expect opponents of similar strength: MAE is 190 when the gap is
  under 100 points and 319 when it exceeds 400.
- **Worst 1% of predictions:** mean error 849 points, 65% of them underestimates (strong
  players rated much lower).
- Inspected cases include a 2500 player trying a joke opening and games that look like
  smurfing (a strong player on a low-rated account), where the game is genuinely
  uninformative or misleading about the account's rating.

---

## 9. Human vs. model

The app's **Guess the Elo** page shows test games without names or ratings, asks the visitor
to rate both players, and stores the answer (a random session id and the numbers, no personal
data) in a private Hugging Face dataset. The comparison of human and model error, overall and
by rating, will be added here once enough answers have been collected.

---

## 10. Serving and deployment

**Inference** (`src/predict.py`, `src/analysis.py`): a Lichess link or PGN → the game is
fetched through the Lichess API (one request at a time, a `User-Agent` naming the app, clocks
on, Lichess' evaluations never requested) → checked against the training filters → Stockfish
19 at 5,000 nodes per position, exactly as in training → the three models (~60 ms on CPU) →
quantiles per player. The "analyze a game" page also shows how the estimate evolves move by
move; the "rate a player" page rates a user's latest games one by one.

**Deployment.**

| Piece | Where |
|---|---|
| App | Streamlit Community Cloud, Python 3.13, `requirements.txt` with pinned versions and CPU-only PyTorch |
| Models | Hugging Face model repo, downloaded at startup |
| Stockfish 19 | official Linux build downloaded at startup, verified by SHA-256 |
| Quiz answers | private Hugging Face dataset, written in batches every 10 minutes with a fine-grained token kept in the host's secrets |
| Alternative | `Dockerfile` (same estimates as the cloud deployment) |

The app needs ~700 MB of RAM; analysing one game takes a few seconds, mostly Stockfish.

---

## 11. Engineering

- **Layout:** reusable code in `src/` (data, features, models, training, evaluation, serving);
  notebooks only import from `src/` and explain; the app only draws.
- **Configuration:** one YAML per model in `configs/`; paths, filters, quotas and the forbidden
  columns in `src/config.py`.
- **Reproducibility:** fixed seeds, hash-based sampling and splitting, fixed engine budget and
  version, MLflow runs and traces for every model.
- **Tests:** pytest with small PGN fixtures: PGN and clock parsing, filters, sampling, features,
  tensor shapes, the anti-leakage gate and split, the Lichess client (mocked), the quiz and
  model storage. **CI** (GitHub Actions) runs `ruff` and `pytest` on every push, with the same
  Stockfish build as the app.

---

## 12. Limitations and future work

**Limitations.**

- **Range:** trained on 600–2800; it cannot estimate beyond (a 3,000+ player comes out around
  2,200).
- **One game is noisy:** a single blunder can move an estimate by hundreds of points;
  averaging over several games is steadier.
- **Regression to the mean** at both ends, and intervals too narrow there.
- **Mismatched opponents and smurfs** break the assumption that opponents are of similar
  strength.
- **Scope:** Lichess ratings only; blitz and rapid only; tied to one Stockfish version and node
  budget.

**Future work.**

- Larger quotas at the extremes and more months.
- Combine several games of the same player into one estimate.
- Board-state inputs, or pre-training on unlabelled games.
- Calibrated intervals (e.g. conformal prediction), especially at the extremes.
- Analyse the human answers from the quiz (section 9).

---

## 13. Related work

- **Maia Chess.** McIlroy-Young, Sen, Kleinberg and Anderson,
  [*Aligning Superhuman AI with Human Behavior: Chess as a Model System*](https://arxiv.org/abs/2006.01855),
  KDD 2020. Neural networks trained on Lichess games of a given rating band predict the move a
  human of that level plays. Maia models *move choice given a rating*; this project goes the
  other way, from the moves to the rating.
- **Omori and Tadepalli,**
  [*Chess Rating Estimation from Moves and Clock Times Using a CNN-LSTM*](https://arxiv.org/abs/2409.11506)
  (2024). The closest work: a CNN over board positions and an LSTM with clock times, on
  Lichess games, reporting a test MAE of about 182–183 points. Their data, sample and split differ from this
  project's (here: stratified ratings, a split by player and time, engine features), so the
  numbers are not directly comparable.
- **Kaggle, [Finding Elo](https://www.kaggle.com/c/finding-elo).** A Kaggle competition on
  estimating players' Elo from games.
- **Kaggle, Chess Ratings: Elo vs the Rest of the World** (2010). Predicting game *outcomes*
  better than Elo from historical results, not ratings from moves; see the winner's write-up,
  [Sismanis, *How I won the "Chess Ratings – Elo vs the Rest of the World" Competition*](https://arxiv.org/abs/1012.4571).
