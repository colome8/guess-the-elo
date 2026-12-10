# Guess the Elo, explained simply

A plain-language tour of the project for readers new to chess ratings or machine learning.
The technical version, with every number, is [REPORT.md](REPORT.md).

## The idea in one paragraph

Show a computer one chess game, only the moves and how much time each player had left, and
ask: *how strong were these two players?* On Lichess, strength is a **rating**: beginners are
around 800, club players around 1600, masters above 2300. The model answers with a number and
a range ("about 1650, probably between 1400 and 1900"). It is wrong by about **195 points on
average**, against 439 for a guess that knows only the time control. You can play against it
at [guess-the-elo.streamlit.app](https://guess-the-elo.streamlit.app/).

> **Everyday picture:** guessing someone's age from watching them walk for thirty seconds.
> One short look is not enough to be exact, but posture and pace are real clues. In chess the
> clues are the mistakes, the opening, and how the clock is used.

## Step 1: getting the games

Lichess publishes every game ever played on the site, free for anyone to use. One month is
about 95 million games and 30 GB compressed: too much to download. So the program **streams**
the file, like watching a video online instead of downloading it, and reads 40 small slices
spread over the month (about 6% of it). It keeps only games that make sense to learn from:
blitz and rapid (3 to 25 minutes or so), no computer accounts, no abandoned games, at least
10 moves each, with clock times.

It then picks games so that every rating level is equally represented. Picked at random, most
games would come from average players, and the model would rarely see beginners or experts.

> **Everyday picture:** a national survey that sets a quota per region, so small regions are
> heard too.

Players' names are replaced by scrambled codes, and their ratings are kept apart: they are the
answer, so the model must never see them as input.

## Step 2: measuring the quality of every move

**Stockfish**, the strongest free chess program, looks at every position and says who is
winning and by how much. Comparing the position before and after a move tells how much that
move cost: zero for a perfect move, a lot for a blunder. Strong players lose little per move.

The program uses a fixed, small amount of Stockfish thinking per position. It is about as good
as thinking 200 times longer, and fast enough to use live in the app.

## Step 3: a fair test

The model is tested on **players it has never seen**, from a **later month** than the games it
learned from. Otherwise it could remember a person's style and their rating instead of learning
to judge play, like a teacher reusing homework questions in the exam. A separate experiment
checked how much this mattered: here, very little, because most players appear only once or
twice. Now that is measured, not assumed.

## Step 4: three models, then their average

1. **LightGBM** sees a summary sheet per player: average move quality, time per move, the
   opening, and the same numbers for the opponent. It is a long chain of small decision trees,
   each fixing the mistakes of the previous ones. Surprise: the most useful clue is how
   accurately the **opponent** played the opening. Lichess pairs players of similar strength,
   so the opponent is a second witness of your level.
2. **A GRU**, a neural network that reads the game move by move, keeping a running memory,
   once from the start and once from the end. It sees the order and the exact moves, which a
   summary sheet loses.
3. **A transformer**, the kind of network behind modern language models. Every move can look
   directly at every other move and decide which ones matter. It learned to look at what
   happens right after a mistake: did the opponent punish it?

Each model gives three numbers: a low, a middle and a high estimate. Averaging the three
models works better than any one of them, because they make different mistakes.

> **Everyday picture:** when a crowd guesses the number of sweets in a jar, the average guess
> usually beats almost every individual.

## What we learned

- **Move quality is the strongest clue.** Without Stockfish the error grows by about 25 points.
- **Reading the game as a sequence beats summaries,** for short and long games alike.
- **Who won barely helps:** between evenly matched players, the result says little about level.
- **The first 20 moves carry most of the information.**
- **The range is honest:** the true rating falls inside the model's range about 80% of the time,
  as intended.
- **The model is cautious at the extremes.** It rates beginners a bit too high and experts too
  low, and it cannot go above about 2800, where it saw almost no games.

## The app

- **Guess the Elo:** step through a game, guess both ratings, then see how you and the model
  did. Answers are saved anonymously to compare people with the model.
- **Analyze a game:** paste a Lichess link and get an estimate for each player, and how it
  changes move by move.
- **Rate a player:** type a Lichess username and see the model rate their latest games.

## Words used here

| Word | Meaning |
|---|---|
| Rating (Elo) | a number for a player's strength, built from wins and losses |
| Blitz / rapid | fast games: roughly 3–8 and 8–25 minutes per player |
| Blunder | a very bad move |
| Stockfish | a free, very strong chess program |
| Model | a program that learns patterns from examples |
| Training / test | the examples it learns from / the ones kept aside to check it |
| Neural network | a model made of many small adjustable steps, tuned from examples |
| Average error (MAE) | how far off the guesses are, on average, in rating points |
