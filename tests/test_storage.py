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


def test_the_space_gets_the_app_and_nothing_private():
    sys.path.insert(0, str(ROOT / "deploy"))
    import hf_push

    files = hf_push.space_files()
    assert {"Dockerfile", "README.md", "requirements-app.txt", "app/streamlit_app.py",
            "app/assets/quiz_games.parquet", "src/predict.py"} <= set(files)
    assert all(path.is_file() for path in files.values())
    assert not any(name.startswith(("data/", "models/", "notebooks/", "tests/", ".claude"))
                   or name in {"CLAUDE.md", "PLAN.md", "mlflow.db"} for name in files)
    assert "sdk: docker" in files["README.md"].read_text(encoding="utf-8")
