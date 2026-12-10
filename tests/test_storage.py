import pickle
import sys
from pathlib import Path

import huggingface_hub

from src import config
from src.models import storage

ROOT = Path(__file__).resolve().parents[1]


def test_load_model_downloads_a_missing_model_from_the_models_repo(tmp_path, monkeypatch):
    calls = []

    def fake_download(repo_id, filename, local_dir):
        calls.append((repo_id, filename))
        path = Path(local_dir) / filename
        path.write_bytes(pickle.dumps({"a": "model"}))
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(config, "MODELS_REPO", "someone/models")
    assert storage.load_model("served", tmp_path) == {"a": "model"}
    assert storage.load_model("served", tmp_path) == {"a": "model"}  # now on disk
    assert calls == [("someone/models", "served.pkl")]


def test_load_model_without_a_models_repo_reads_the_local_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_REPO", None)
    storage.save_model("local", [1, 2], tmp_path)
    assert storage.load_model("local", tmp_path) == [1, 2]


def test_only_the_served_models_and_their_card_are_uploaded():
    sys.path.insert(0, str(ROOT / "deploy"))
    import hf_push

    assert set(hf_push.model_files()) == {
        f"{config.MAIN_MODEL}.pkl", f"{config.FALLBACK_MODEL}.pkl", "README.md"}


def test_ensure_stockfish_keeps_an_existing_binary(tmp_path):
    from src.features.engine import ensure_stockfish

    binary = tmp_path / "stockfish"
    binary.write_bytes(b"binary")
    assert ensure_stockfish(binary)
    assert binary.read_bytes() == b"binary"  # not downloaded again


def test_requirements_pin_the_versions_the_models_were_pickled_with():
    import lightgbm
    import sklearn

    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert f"lightgbm=={lightgbm.__version__}" in lines
    assert f"scikit-learn=={sklearn.__version__}" in lines
