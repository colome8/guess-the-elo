---
tags:
  - chess
  - tabular-regression
---

# Guess the Elo: served models

Pickled models served by the Guess the Elo app. Each one predicts, for both players of a
Lichess blitz or rapid game, the median rating and the 10% and 90% quantiles.

| File | Members (weights) | Inputs | Test MAE |
|---|---|---|---|
| `ensemble_engine.pkl` | LightGBM 0.2, GRU 0.3, transformer (ALiBi) 0.5 | moves, clocks, Stockfish 19 at 5,000 nodes | 194.5 |
| `ensemble_no_engine.pkl` | same, without engine inputs | moves, clocks | 219.3 |

- Data: the Lichess open database (CC0), games of 2026-09/10 for training and 2026-11 for
  the test, split by player and by time; ratings 600–2800.
- The test players never appear in training. The models never see names, titles or ratings.
- Loading requires the project's code (`src/`) and the pinned versions of LightGBM,
  scikit-learn and PyTorch, since these are Python pickles. Only load pickles you trust.
