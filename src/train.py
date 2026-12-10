"""Train a model, evaluate it on validation and test, and log everything to MLflow.

Usage::

    python -m src.train --model baseline_mean

reads ``configs/baseline_mean.yaml``. Model choices are made on the validation metrics; the
test metrics are logged so that every model is reported on exactly the same test set.

Runs and traces go to the MLflow server and experiment set in ``src/config.py``. Each model
produces one trace (``train_model`` -> ``fit``, ``evaluate_<split>``) linked to its run, and
loading the data produces a ``load_splits`` trace. Spans record compact values (sizes,
learned parameters, metrics) instead of whole DataFrames, which would be large and slow
to serialize.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
import yaml
from mlflow.entities import SpanType

from src import config
from src.data.split import load_split
from src.evaluate import error_by_bucket, evaluate
from src.models.baseline import LinearBaseline, MeanBaseline, Model
from src.models.ensemble import EnsembleModel
from src.models.gru import GruNet
from src.models.lgbm import LgbmModel
from src.models.sequence import SequenceModel
from src.models.transformer import TransformerNet

BUILDERS: dict[str, Callable[[dict], Model]] = {
    "mean": lambda params: MeanBaseline(),
    "linear": lambda params: LinearBaseline(params["features"]),
    "lgbm": lambda params: LgbmModel(
        params["groups"],
        params.get("params"),
        num_boost_round=params.get("num_boost_round", 5000),
        early_stopping_rounds=params.get("early_stopping_rounds", 100),
    ),
    "gru": lambda params: SequenceModel(
        GruNet, params.get("use_engine", True), params.get("net"), params.get("train")
    ),
    "transformer": lambda params: SequenceModel(
        TransformerNet, params.get("use_engine", True), params.get("net"), params.get("train")
    ),
    # Members are loaded from models/ (train them first); weights are chosen on validation.
    "ensemble": lambda params: EnsembleModel(params["members"], loader=load_model),
}


def load_config(name: str, configs_dir: Path = config.CONFIGS_DIR) -> dict:
    """Hyperparameters of a model from ``configs/<name>.yaml``."""
    return yaml.safe_load((configs_dir / f"{name}.yaml").read_text(encoding="utf-8"))


def build_model(params: dict) -> Model:
    return BUILDERS[params["model"]](params)


def set_seeds(seed: int = config.SEED) -> None:
    """Seed NumPy's global generator (models also get their own seed, e.g. LightGBM's).

    Python's ``random`` module is deliberately left alone: MLflow draws trace and span ids
    from it, so re-seeding it would give every trace the same id and merge their spans.
    """
    np.random.seed(seed)


def utf8_output() -> None:
    """Write stdout and stderr as UTF-8.

    MLflow prints emoji, which crash Python on Windows when the output is redirected to a
    file (the default encoding there is cp1252).
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def configure_mlflow() -> None:
    """Use the configured server and an existing experiment (never creates a new one)."""
    utf8_output()
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment_id=config.MLFLOW_EXPERIMENT_ID)


# Which file assigns the games to train/val/test. "random_by_game" is only for the leakage
# experiment (PLAN 5.2); its runs and files get RANDOM_SUFFIX so they never replace a model.
SPLIT_FILES = {"by_player": config.SPLITS_PATH, "random_by_game": config.RANDOM_SPLITS_PATH}
RANDOM_SUFFIX = "__random_split"


def load_splits(
    names: tuple[str, ...] = ("train", "val", "test"), splits_path: Path = config.SPLITS_PATH
) -> dict[str, pl.DataFrame]:
    """Read the games of every split (traced as file I/O)."""
    path = splits_path.relative_to(config.ROOT_DIR).as_posix()
    with mlflow.start_span(name="load_splits") as span:
        span.set_inputs({"splits": list(names), "path": path})
        splits = {name: load_split(name, splits_path) for name in names}
        span.set_outputs({name: {"games": games.height} for name, games in splits.items()})
    return splits


def run(name: str, splits: dict[str, pl.DataFrame], params: dict) -> tuple[Model, dict[str, dict]]:
    """Fit on ``splits["train"]`` and evaluate on every other split (one trace)."""
    set_seeds()
    with mlflow.start_span(name="train_model", span_type=SpanType.CHAIN) as root:
        root.set_inputs(
            {"config": name, "params": params, "games": {s: g.height for s, g in splits.items()}}
        )
        with mlflow.start_span(name="fit") as span:
            span.set_inputs({"model": params["model"], "train_games": splits["train"].height})
            model = build_model(params).fit(splits["train"], splits.get("val"))
            span.set_outputs(model.describe())
        results = {}
        for split, games in splits.items():
            if split == "train":
                continue
            with mlflow.start_span(name=f"evaluate_{split}") as span:
                span.set_inputs({"split": split, "games": games.height})
                predictions = model.predict(games)
                results[split] = {
                    "metrics": evaluate(predictions, games),
                    "by_bucket": error_by_bucket(predictions, games),
                    "predictions": predictions,
                }
                span.set_outputs(results[split]["metrics"])
        root.set_outputs({split: result["metrics"] for split, result in results.items()})
    return model, results


def log_run(name: str, params: dict, results: dict[str, dict]) -> None:
    """Log parameters, metrics and per-bucket errors to the active MLflow run."""
    with tempfile.TemporaryDirectory() as tmp:
        mlflow.log_params({"config": name, **{k: json.dumps(v) for k, v in params.items()}})
        for split, result in results.items():
            mlflow.log_metrics({f"{split}_{k}": v for k, v in result["metrics"].items()})
            path = Path(tmp) / f"{split}_error_by_bucket.csv"
            result["by_bucket"].write_csv(path)
            mlflow.log_artifact(str(path))


def epoch_metrics(row: dict) -> dict[str, float]:
    """One epoch of a learning curve, under names that cannot overwrite the final metrics.

    MLflow shows the last value logged under a name, so an epoch's ``val_mae`` would hide
    the validation MAE of the model that was kept.
    """
    return {f"epoch_{k}": v for k, v in row.items() if k != "epoch"}


def save_model(name: str, model: Model) -> Path:
    """Pickle the fitted model to ``models/<name>.pkl`` (not versioned)."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.MODELS_DIR / f"{name}.pkl"
    with path.open("wb") as file:
        pickle.dump(model, file)
    return path


def load_model(name: str) -> Model:
    with (config.MODELS_DIR / f"{name}.pkl").open("rb") as file:
        return pickle.load(file)  # only our own files, written by save_model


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
    parser.add_argument("--split", choices=list(SPLIT_FILES), default="by_player",
                        help="random_by_game only for the leakage experiment")
    args = parser.parse_args()

    configure_mlflow()
    try:
        splits = load_splits(splits_path=SPLIT_FILES[args.split])
        suffix = RANDOM_SUFFIX if args.split == "random_by_game" else ""
        for config_name in args.model:
            params = load_config(config_name)
            name = config_name + suffix
            with mlflow.start_run(run_name=name) as active_run:
                mlflow.set_tag("split", args.split)
                model, results = run(name, splits, params)
                trace_id = mlflow.get_last_active_trace_id()
                print(f"[{name}] run {active_run.info.run_id} | trace {trace_id}", flush=True)
                log_run(name, params, results)
                for row in getattr(model, "history_", []):  # learning curves of neural nets
                    mlflow.log_metrics(epoch_metrics(row), step=row["epoch"])
            save_predictions(name, results)
            save_model(name, model)
            print(format_results(name, results))
    finally:
        mlflow.flush_trace_async_logging()


if __name__ == "__main__":
    main()
