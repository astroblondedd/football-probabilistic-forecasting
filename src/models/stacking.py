"""L2-regularised multinomial logistic meta-model over base forecasts."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import META_L2


def log_ratios(probs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Log-odds of home and away against the draw."""
    logs = np.log(np.clip(probs, 1e-6, 1.0))
    return np.column_stack([logs[:, 0] - logs[:, 1], logs[:, 2] - logs[:, 1]])


def meta_features(
    base_probs: list[NDArray[np.float64]], elo_diff: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Base-model log-odds plus the pre-match Elo difference."""
    return np.column_stack([*map(log_ratios, base_probs), elo_diff / 400.0])


def fit_predict_meta(
    train_x: NDArray[np.float64], train_y: NDArray[np.int64], test_x: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Fit on out-of-fold base forecasts only, then predict (M, 3) probabilities."""
    model = make_pipeline(StandardScaler(), LogisticRegression(alpha=META_L2, max_iter=1000))
    return model.fit(train_x, train_y).predict_proba(test_x)
