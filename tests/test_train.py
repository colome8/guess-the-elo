import io
import random
import sys

from src import config
from src.train import epoch_metrics, load_config, set_seeds, utf8_output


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


def test_epoch_metrics_do_not_shadow_final_metrics():
    row = {"epoch": 3, "train_loss": 0.2, "val_loss": 0.1, "val_mae": 212.0, "seconds": 60.0}
    logged = epoch_metrics(row)
    assert set(logged) == {"epoch_train_loss", "epoch_val_loss", "epoch_val_mae", "epoch_seconds"}


def uses_engine(name: str) -> bool:
    params = load_config(name)
    if params["model"] == "ensemble":
        return any(uses_engine(member) for member in params["members"])
    if params["model"] == "lgbm":
        return "engine" in params["groups"]
    return params.get("use_engine", False)


def test_served_models_have_configs_and_fallback_needs_no_engine():
    main = load_config(config.MAIN_MODEL)
    fallback = load_config(config.FALLBACK_MODEL)
    for member in main.get("members", []) + fallback.get("members", []):
        load_config(member)  # every member has a config
    assert uses_engine(config.MAIN_MODEL)
    assert not uses_engine(config.FALLBACK_MODEL)
    assert fallback["model"] == main["model"]
