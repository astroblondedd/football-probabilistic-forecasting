"""Naive baseline: historical outcome frequencies from the training window."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class FrequencyBaseline:
    """Predict the same smoothed home/draw/away frequencies for every match."""

    def fit(self, outcomes: NDArray[np.int64]) -> FrequencyBaseline:
        counts = np.bincount(outcomes, minlength=3) + 1.0  # Laplace smoothing
        self.frequencies_ = counts / counts.sum()
        return self

    def predict_proba(self, n_matches: int) -> NDArray[np.float64]:
        return np.tile(self.frequencies_, (n_matches, 1))
