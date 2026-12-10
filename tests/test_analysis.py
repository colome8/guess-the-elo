import pytest

from src.analysis import analyze, analyze_user
from src.predict import InvalidGame


def one_game(sample_pgn_text, game_id):
    return "[Event " + next(b for b in sample_pgn_text.split("[Event ") if game_id in b)


def test_analyze_one_game(sample_pgn_text, ensemble, evals):
    pgn = one_game(sample_pgn_text, "Bd5Me3wz")
    calls = []

    def evaluate(game):
        calls.append(game["game_id"][0])
        return evals.filter(evals["game_id"] == game["game_id"][0])

    result = analyze(pgn, ensemble, "tiny", evaluate)
    assert calls == ["Bd5Me3wz"]
    assert result.estimates["color"].to_list() == [0, 1]
    assert (result.estimates["q10"] <= result.estimates["q90"]).all()
    assert len(result.evals) == result.row["num_plies"] + 1
    assert set(result.names) == {"white", "black"}
    assert result.curve["plies"].max() == result.row["num_plies"]
    # The last point of the curve is the estimate for the whole game.
    last = result.curve.filter(result.curve["plies"] == result.row["num_plies"]).sort("color")
    assert last["pred"].to_list() == pytest.approx(result.estimates["pred"].to_list())


def test_analyze_rejects_games_it_cannot_rate(sample_pgn_text, ensemble):
    with pytest.raises(InvalidGame):
        analyze(one_game(sample_pgn_text, "hqS3vrjU"), ensemble, "tiny", lambda game: None)


def test_analyze_user(sample_pgn_text, ensemble, evals):
    # The same user in three games: as Black, as White (other case) and in a too-short game.
    pgn = (sample_pgn_text.replace('"player_02"', '"Someone"')
           .replace('"player_09"', '"someone"').replace('"player_05"', '"Someone"'))
    progress = []
    result = analyze_user(
        pgn, "SOMEONE", ensemble,
        lambda game: evals.filter(evals["game_id"] == game["game_id"][0]),
        progress=lambda done, total: progress.append((done, total)),
    )
    games = result.games.sort("game_id")
    assert games["game_id"].to_list() == ["Bd5Me3wz", "c4CXLdRD"]
    assert games["color"].to_list() == [0, 1]
    assert games["opponent"].to_list() == ["player_10", "player_01"]
    assert progress == [(1, 2), (2, 2)]
    assert result.rejected == {"too_short": 1}
    summary = result.summary()
    assert summary["games"].sum() == 2
    assert (summary["mean_abs_error"] >= 0).all()


def test_analyze_user_without_rateable_games(sample_pgn_text, ensemble):
    pgn = sample_pgn_text.replace('"player_07"', '"Someone"')  # only a game against a bot
    result = analyze_user(pgn, "someone", ensemble, lambda game: None)
    assert result.games.is_empty()
    assert result.rejected == {"bot": 1}
