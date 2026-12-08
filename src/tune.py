"""Tune the LightGBM hyperparameters with Optuna, on the validation MAE.

Only the median model (quantile 0.5, the point prediction) is tuned; the 0.1 and 0.9
models reuse its hyperparameters. Optuna's TPE sampler proposes each new trial near the
best ones seen so far, which needs far fewer trials than a grid. The test set is never used.

The best hyperparameters are written to ``configs/<model>_tuned.yaml`` (and to the
``_tuned`` config of every model passed with ``--also``), and every trial is logged to
MLflow.

Usage::

    python -m src.tune --model lgbm_engine --trials 40 --also lgbm_engine_outcome
"""

from __future__ import annotations

import argparse

import mlflow
import optuna
import yaml

from src import config
from src.data.split import load_split
from src.evaluate import evaluate
from src.models.lgbm import LgbmModel
from src.train import configure_mlflow, load_config


def suggest_params(trial: optuna.Trial) -> dict:
    """Search space: tree size, learning rate, regularisation and subsampling."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 1000, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "bagging_freq": 1,
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True),
    }


def tuned_config(base: dict, params: dict, tuned_for: str) -> dict:
    """A copy of ``base`` with the tuned hyperparameters."""
    return {**base, "params": params, "tuned_on": f"{tuned_for} (validation MAE, Optuna)"}


def write_config(name: str, content: dict) -> None:
    path = config.CONFIGS_DIR / f"{name}_tuned.yaml"
    header = "# Written by `python -m src.tune`; do not edit by hand.\n"
    path.write_text(header + yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    print(f"Wrote {path.relative_to(config.ROOT_DIR)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="LightGBM config name in configs/")
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--also", nargs="*", default=[], help="configs that reuse the result")
    args = parser.parse_args()

    base = load_config(args.model)
    train, val = load_split("train"), load_split("val")

    def objective(trial: optuna.Trial) -> float:
        model = LgbmModel(
            base["groups"],
            suggest_params(trial),
            quantiles=(0.5,),
            num_boost_round=base.get("num_boost_round", 5000),
            early_stopping_rounds=base.get("early_stopping_rounds", 100),
        ).fit(train, val)
        trial.set_user_attr("trees", model.boosters_[0.5].num_trees())
        return evaluate(model.predict(val), val)["mae"]

    def log_trial(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        mlflow.log_metric("val_mae", trial.value, step=trial.number)
        mlflow.log_metric("best_val_mae", study.best_value, step=trial.number)
        print(f"trial {trial.number:>3}: MAE {trial.value:6.1f} (best {study.best_value:6.1f}) "
              f"{trial.params} trees={trial.user_attrs['trees']}", flush=True)

    configure_mlflow()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=config.SEED)
    )
    with mlflow.start_run(run_name=f"tune_{args.model}"):
        mlflow.log_params({"config": args.model, "trials": args.trials})
        study.optimize(objective, n_trials=args.trials, callbacks=[log_trial])
        best = {**study.best_params, "bagging_freq": 1}
        mlflow.log_params({f"best_{k}": v for k, v in best.items()})
        mlflow.log_metric("best_val_mae_final", study.best_value)

    print(f"Best validation MAE {study.best_value:.1f} with {best}")
    write_config(args.model, tuned_config(base, best, args.model))
    for other in args.also:
        write_config(other, tuned_config(load_config(other), best, args.model))


if __name__ == "__main__":
    main()
