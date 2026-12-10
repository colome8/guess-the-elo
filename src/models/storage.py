"""Save and load fitted models (``models/<name>.pkl``, not versioned).

Kept apart from ``src.train`` so that the app can load a model without importing MLflow.
When ``config.MODELS_REPO`` is set (the deployed app), a missing model file is downloaded
from that Hugging Face model repo first:

    python -m src.models.storage --download    # the served models, before the app starts
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from src import config
from src.models.baseline import Model


def save_model(name: str, model: Model, models_dir: Path = config.MODELS_DIR) -> Path:
    """Pickle the fitted model to ``models/<name>.pkl``."""
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{name}.pkl"
    with path.open("wb") as file:
        pickle.dump(model, file)
    return path


def fetch_model(
    name: str, models_dir: Path = config.MODELS_DIR, repo_id: str | None = None
) -> Path:
    """``models/<name>.pkl``, downloaded from the models repo if it is not there yet."""
    path = models_dir / f"{name}.pkl"
    repo_id = repo_id or config.MODELS_REPO
    if path.exists() or not repo_id:
        return path
    from huggingface_hub import hf_hub_download  # only needed by the deployed app

    return Path(hf_hub_download(repo_id, f"{name}.pkl", local_dir=models_dir))


def load_model(name: str, models_dir: Path = config.MODELS_DIR) -> Model:
    with fetch_model(name, models_dir).open("rb") as file:
        return pickle.load(file)  # only our own files, written by save_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the served models.")
    parser.add_argument("--download", action="store_true", required=True)
    parser.parse_args()
    if not config.MODELS_REPO:
        print("MODELS_REPO is not set: using the local models/ folder")
        return
    for name in (config.MAIN_MODEL, config.FALLBACK_MODEL):
        print(f"{name}: {fetch_model(name)}")


if __name__ == "__main__":
    main()
