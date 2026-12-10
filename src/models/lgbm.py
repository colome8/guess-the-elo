"""LightGBM quantile regression on the per-player feature table.

One model per quantile (0.1, 0.5 and 0.9). Each one minimises the *pinball loss*: for
quantile ``q``, an under-prediction of ``e`` points costs ``q * e`` and an over-prediction
costs ``(1 - q) * e``. With ``q = 0.9`` falling short is 9 times more expensive than
overshooting, so the model learns a value that the true rating exceeds only ~10% of the
time. The median (``q = 0.5``) is the point prediction, since it minimises the MAE.

Every row is one player of one game (see ``src/features/build.py``), so a single model
serves both colours. Early stopping uses the validation set.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from src import config
from src.features.build import (
    CATEGORICAL_FEATURES,
    KEYS,
    PART_SENTINELS,
    feature_columns,
    load_player_features,
    parts_for,
)
from src.models.inputs import model_inputs, player_keys, player_targets

QUANTILES = (0.1, 0.5, 0.9)
FIXED_PARAMS = {
    "objective": "quantile",
    "metric": "quantile",
    "seed": config.SEED,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
    "num_threads": config.LGBM_NUM_THREADS,
}

FeatureLoader = Callable[[tuple[str, ...]], pl.DataFrame]


class LgbmModel:
    """Quantile LightGBM models over the feature groups given in the config."""

    def __init__(
        self,
        groups: Sequence[str],
        params: dict | None = None,
        quantiles: Sequence[float] = QUANTILES,
        num_boost_round: int = 5000,
        early_stopping_rounds: int = 100,
        feature_loader: FeatureLoader = load_player_features,
    ) -> None:
        self.groups = list(groups)
        self.feature_columns = feature_columns(self.groups)
        self.allow_outcome = "outcome" in self.groups
        self.params = dict(params or {})
        self.quantiles = tuple(quantiles)
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.feature_loader = feature_loader

    # -- data ---------------------------------------------------------------------------------
    def rows(self, games: pl.DataFrame, with_targets: bool = True) -> pl.DataFrame:
        """Player rows of ``games``: keys, true rating (if ``with_targets``) and features.

        Prediction does not need the ratings, so games without them (the app) work too.
        """
        parts = parts_for(self.groups)
        keys = player_targets(games) if with_targets else player_keys(games)
        rows = keys.join(self.feature_loader(parts), on=KEYS, how="left")
        sentinels = [pl.col(PART_SENTINELS[part]).is_null() for part in parts]
        missing = rows.filter(pl.any_horizontal(sentinels)).height
        if missing:
            raise ValueError(f"{missing} player rows have no features")
        return rows

    def matrix(self, rows: pl.DataFrame) -> pd.DataFrame:
        x = model_inputs(rows, self.feature_columns, self.allow_outcome).to_pandas()
        for column, categories in self.categories_.items():
            known = x[column].where(x[column].isin(categories))  # unseen in train -> missing
            x[column] = pd.Categorical(known, categories=categories)
        return x

    # -- training -----------------------------------------------------------------------------
    def fit(self, games: pl.DataFrame, val: pl.DataFrame | None = None) -> LgbmModel:
        train_rows = self.rows(games)
        self.categories_ = {
            column: sorted(train_rows[column].drop_nulls().unique().to_list())
            for column in CATEGORICAL_FEATURES
            if column in self.feature_columns
        }
        x, y = self.matrix(train_rows), train_rows["elo"].to_numpy()
        train_set = lgb.Dataset(x, y, free_raw_data=False)
        valid_sets, callbacks = [], []
        if val is not None:
            val_rows = self.rows(val)
            valid_sets = [lgb.Dataset(self.matrix(val_rows), val_rows["elo"].to_numpy(),
                                      reference=train_set)]
            callbacks = [lgb.early_stopping(self.early_stopping_rounds, verbose=False)]
        self.boosters_ = {}
        for q in self.quantiles:
            params = FIXED_PARAMS | self.params | {"alpha": q}
            self.boosters_[q] = lgb.train(
                params, train_set, self.num_boost_round, valid_sets=valid_sets,
                callbacks=callbacks,
            )
        return self

    # -- prediction ---------------------------------------------------------------------------
    def predict_rows(self, rows: pl.DataFrame) -> pl.DataFrame:
        """Predictions for player rows: ``game_id, color, pred, q10, q90``."""
        x = self.matrix(rows)
        raw = np.column_stack([self.boosters_[q].predict(x) for q in self.quantiles])
        raw = np.sort(raw, axis=1)  # quantile models are independent and may cross
        by_q = dict(zip(self.quantiles, raw.T, strict=True))
        pred = by_q[0.5]
        return rows.select(KEYS).with_columns(
            pred=pl.Series(pred),
            q10=pl.Series(by_q.get(0.1, pred)),
            q90=pl.Series(by_q.get(0.9, pred)),
        )

    def predict(self, games: pl.DataFrame) -> pl.DataFrame:
        return self.predict_rows(self.rows(games, with_targets=False))

    def describe(self) -> dict:
        """Number of trees per quantile and the most important features of the median."""
        median = self.boosters_[0.5]
        gain = median.feature_importance(importance_type="gain")
        top = sorted(zip(median.feature_name(), gain, strict=True), key=lambda t: -t[1])[:15]
        return {
            "trees": {str(q): booster.num_trees() for q, booster in self.boosters_.items()},
            "n_features": len(self.feature_columns),
            "top_features_by_gain": {name: round(float(g), 1) for name, g in top},
        }
