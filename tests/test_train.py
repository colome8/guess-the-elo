import io
import random
import sys

from src.train import set_seeds, utf8_output


def test_set_seeds_leaves_python_random_alone():
    """MLflow draws trace ids from ``random``; re-seeding it made every trace id identical."""
    random.seed(1)
    expected = random.random()
    random.seed(1)
    set_seeds()
    assert random.random() == expected


def test_utf8_output_survives_emoji(monkeypatch):
    """MLflow prints emoji; a cp1252 stream (Windows, redirected to a file) used to crash."""
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="cp1252", newline="\n")
    monkeypatch.setattr(sys, "stdout", stream)
    utf8_output()
    print("\U0001f3c3 run")
    sys.stdout.flush()
    assert buffer.getvalue().decode("utf-8") == "\U0001f3c3 run\n"
