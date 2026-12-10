import pytest

from src.analysis import analyze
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
