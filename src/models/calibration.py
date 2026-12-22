"""Post-hoc temperature scaling."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from src.eval.metrics import log_loss


def apply_temperature(probs: NDArray[np.float64], temperature: float) -> NDArray[np.float64]:
    """Rescale log-probabilities. T > 1 softens a forecast, T < 1 sharpens it."""
    return softmax(np.log(np.clip(probs, 1e-12, 1.0)) / temperature, axis=1)


def fit_temperature(probs: NDArray[np.float64], outcomes: NDArray[np.int64]) -> float:
    """Temperature that minimises log loss on earlier out-of-fold forecasts."""

    def objective(log_temperature: float) -> float:
        return float(log_loss(apply_temperature(probs, np.exp(log_temperature)), outcomes).mean())

    solution = minimize_scalar(objective, bounds=(np.log(0.25), np.log(4.0)), method="bounded")
    return float(np.exp(solution.x))
