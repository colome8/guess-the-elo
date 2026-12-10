from pathlib import Path

import polars as pl
import pytest

from src import config
from src.answers import AnswerStore, read_answers
from src.predict import read_games
from src.quiz import QUIZ_COLUMNS, Scoreboard, make_round, quiz_games
from src.replay import format_clock, move_list, position_at, san_moves

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def fake_split(n: int = 40) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """``n`` copies of one real game with ratings in four buckets, and their predictions."""
    games = read_games((Path(__file__).parent / "fixtures" / "sample_games.pgn")
                       .read_text(encoding="utf-8")).games.head(1)
    games = pl.concat([games] * n).with_columns(
        game_id=pl.format("g{}", pl.int_range(pl.len())),
        white_elo=1000 + pl.int_range(pl.len()) % 4 * 500,
    ).with_columns(black_elo=pl.col("white_elo") + 50, rating_bucket=pl.col("white_elo"))
    predictions = pl.concat(
        [games.select("game_id", color=pl.lit(c, pl.Int8), pred=pl.lit(1500.0),
                      q10=pl.lit(1200.0), q90=pl.lit(1800.0)) for c in (0, 1)]
    )
    evals = games.select("game_id", evals_cp=pl.int_ranges(0, pl.col("num_plies") + 1) * 10)
    return games, predictions, evals


def test_quiz_games_are_balanced_and_anonymous():
    games, predictions, evals = fake_split()
    quiz = quiz_games(games, predictions, evals, "some_model", n=8)
    assert quiz.columns == QUIZ_COLUMNS
    assert not {"game_id", "white_id", "black_id"} & set(quiz.columns)
    assert not set(config.FORBIDDEN_COLUMNS) - set(config.TARGET_COLUMNS) & set(quiz.columns)
    assert quiz["white_elo"].value_counts()["count"].to_list() == [2, 2, 2, 2]
    assert quiz["quiz_id"].to_list() == [f"{i:03d}" for i in range(1, 9)]
    assert quiz_games(games, predictions, evals, "some_model", n=8).equals(quiz)  # seeded


def test_scoreboard():
    game = {"quiz_id": "001", "white_elo": 1500, "black_elo": 1700,
            "white_pred": 1600.0, "black_pred": 1650.0}
    board = Scoreboard()
    assert board.human_mae() is None
    board.add(make_round(game, 1500, 1500))  # errors 0 and 200 vs. 100 and 50
    assert board.human_mae() == 100
    assert board.model_mae() == 75
    assert board.human_wins() == 0
    board.add(make_round(game, 1500, 1700))
    assert board.human_wins() == 1
    assert board.rounds[0].record()["guess_black"] == 1500


def test_replay():
    moves = ["e2e4", "e7e5", "g1f3", "b8c6"]
    clocks = [180.0, 179.0, 177.5, 170.0]
    start = position_at(moves, clocks, 0)
    assert start.last_move is None and start.white_clock is None
    after = position_at(moves, clocks, 3)
    assert after.last_move.uci() == "g1f3"
    assert (after.white_clock, after.black_clock) == (177.5, 179.0)
    with pytest.raises(IndexError):
        position_at(moves, clocks, 5)
    assert move_list(san_moves(moves)) == "1. e4 e5 2. Nf3 Nc6"
    assert format_clock(65.4) == "1:05"
    assert format_clock(3725) == "1:02:05"


def test_answer_store(tmp_path):
    store = AnswerStore(folder=tmp_path)
    store.save({"quiz_id": "001", "guess_white": 1500}, session="abc")
    store.save({"quiz_id": "002", "guess_white": 1600}, session="abc")
    answers = read_answers(tmp_path)
    assert [a["quiz_id"] for a in answers] == ["001", "002"]
    assert set(answers[0]) == {"time", "session", "quiz_id", "guess_white"}


def test_guess_page_round(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    games, predictions, evals = fake_split()
    quiz_path = tmp_path / "quiz.parquet"
    quiz_games(games, predictions, evals, "some_model", n=8).write_parquet(quiz_path)
    monkeypatch.setattr(config, "QUIZ_PATH", quiz_path)
    monkeypatch.setattr(config, "ANSWERS_DIR", tmp_path / "answers")
    monkeypatch.setattr(config, "ANSWERS_REPO", None)

    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    app.number_input(key="guess_white").set_value(1000)
    app.button[-1].click().run()  # the form's "Reveal" button is the last one
    assert not app.exception
    assert len(app.session_state.scoreboard.rounds) == 1
    [answer] = read_answers(tmp_path / "answers")
    assert answer["guess_white"] == 1000 and answer["guess_black"] == 1500
    assert answer["model_name"] == "some_model"

    next_button = [b for b in app.button if b.label == "Next game"]
    next_button[0].click().run()
    assert app.session_state.revealed is None
    assert app.session_state.position == 1


def test_ending_and_eval_bar():
    from src.replay import ending, format_eval, white_share

    fools_mate = ["f2f3", "e7e5", "g2g4", "d8h4"]
    assert ending(fools_mate, "0-1", "Normal") == "Black won by checkmate"
    assert ending(fools_mate[:2], "1-0", "Normal") == "Black resigned"
    assert ending(fools_mate[:2], "0-1", "Time forfeit") == "White lost on time"
    assert ending(fools_mate[:2], "1/2-1/2", "Normal") == "Draw by agreement"
    assert white_share(0) == 0.5 and white_share(300) > 0.7
    assert format_eval(-150) == "-1.5" and format_eval(10_000) == "M"
