"""Save and load fitted models (``models/<name>.pkl``, not versioned).

Kept apart from ``src.train`` so that the app can load a model without importing MLflow.
"""

from __future__ import annotations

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


def load_model(name: str, models_dir: Path = config.MODELS_DIR) -> Model:
    with (models_dir / f"{name}.pkl").open("rb") as file:
        return pickle.load(file)  # only our own files, written by save_model
