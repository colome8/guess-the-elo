"""Train a model, evaluate it on validation and test, and log everything to MLflow.

Usage::

    python -m src.train --model baseline_mean

reads ``configs/baseline_mean.yaml``. Model choices are made on the validation metrics; the
test metrics are logged so that every model is reported on exactly the same test set.
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from collections.abc import Callable
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
import yaml

from src import config
from src.data.split import load_split
from src.evaluate import error_by_bucket, evaluate
from src.models.baseline import LinearBaseline, MeanBaseline, Model

BUILDERS: dict[str, Callable[[dict], Model]] = {
    "mean": lambda params: MeanBaseline(),
    "linear": lambda params: LinearBaseline(params["features"]),
}


def load_config(name: str, configs_dir: Path = config.CONFIGS_DIR) -> dict:
    """Hyperparameters of a model from ``configs/<name>.yaml``."""
    return yaml.safe_load((configs_dir / f"{name}.yaml").read_text(encoding="utf-8"))


def build_model(params: dict) -> Model:
    return BUILDERS[params["model"]](params)


def set_seeds(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def run(name: str, splits: dict[str, pl.DataFrame], params: dict) -> dict[str, dict]:
    """Fit on ``splits["train"]`` and evaluate on every other split."""
    set_seeds()
    model = build_model(params).fit(splits["train"])
    results = {}
    for split, games in splits.items():
        if split == "train":
            continue
        predictions = model.predict(games)
        results[split] = {
            "metrics": evaluate(predictions, games),
            "by_bucket": error_by_bucket(predictions, games),
            "predictions": predictions,
        }
    return results


def log_to_mlflow(name: str, params: dict, results: dict[str, dict]) -> None:
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=name), tempfile.TemporaryDirectory() as tmp:
        mlflow.log_params({"config": name, **{k: json.dumps(v) for k, v in params.items()}})
        for split, result in results.items():
            mlflow.log_metrics({f"{split}_{k}": v for k, v in result["metrics"].items()})
            path = Path(tmp) / f"{split}_error_by_bucket.csv"
            result["by_bucket"].write_csv(path)
            mlflow.log_artifact(str(path))


def save_predictions(name: str, results: dict[str, dict]) -> None:
    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    for split, result in results.items():
        result["predictions"].write_parquet(config.PREDICTIONS_DIR / f"{name}_{split}.parquet")


def format_results(name: str, results: dict[str, dict]) -> str:
    lines = [f"== {name}"]
    for split, result in results.items():
        m = result["metrics"]
        lines.append(
            f"{split:<5} MAE {m['mae']:6.1f} | RMSE {m['rmse']:6.1f} | R2 {m['r2']:6.3f} | "
            f"80% coverage {m['coverage_80']:.1%} (width {m['interval_width']:.0f}) | "
            f"MAE population {m['mae_population']:6.1f}"
        )
    with pl.Config(tbl_rows=-1, tbl_hide_dataframe_shape=True, float_precision=1):
        lines.append(f"Test error by rating bucket:\n{results['test']['by_bucket']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", nargs="+", required=True, help="config names in configs/")
    args = parser.parse_args()

    splits = {split: load_split(split) for split in ("train", "val", "test")}
    for name in args.model:
        params = load_config(name)
        results = run(name, splits, params)
        log_to_mlflow(name, params, results)
        save_predictions(name, results)
        print(format_results(name, results))


if __name__ == "__main__":
    main()
