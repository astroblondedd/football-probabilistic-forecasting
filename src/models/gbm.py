"""Small, heavily regularised LightGBM 1X2 classifier."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from numpy.typing import NDArray

from src.config import SEED

PARAMS = {
    "objective": "multiclass",
    "n_estimators": 120,
    "learning_rate": 0.03,
    "num_leaves": 6,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.5,
    "reg_lambda": 10.0,
    "random_state": SEED,
    "deterministic": True,
    "force_row_wise": True,
    "n_jobs": 4,
    "verbose": -1,
}


def fit_predict_gbm(
    train_x: pd.DataFrame, train_y: NDArray[np.int64], test_x: pd.DataFrame
) -> NDArray[np.float64]:
    """Fit on the training window and return (M, 3) test probabilities."""
    return LGBMClassifier(**PARAMS).fit(train_x, train_y).predict_proba(test_x)
