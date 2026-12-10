---
title: Guess the Elo
emoji: ♟️
colorFrom: yellow
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
short_description: Guess chess ratings from one game, against an ML model
---

# Guess the Elo

Estimate the Lichess rating of both players from the moves of a single game.

- **Guess the Elo**: rate both players of a test game and compare with the model.
- **Analyze a game**: paste a Lichess link or a PGN; the model gives each player's rating
  with an 80% interval and shows how the estimate changes move by move.
- **Rate a player**: the model rates a user's latest blitz and rapid games one by one.

The model is an ensemble of LightGBM, a GRU and a transformer over the moves, the clocks and
Stockfish 19 evaluations (5,000 nodes per position). Test error: 194.5 rating points on
players never seen in training. It was trained on games rated 600–2800 and cannot estimate
beyond that range.

Answers to the quiz are stored without personal data (a random session id and the numbers).
