"""Proper scoring rules for 1X2 forecasts."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

OUTCOMES = ("H", "D", "A")  # ordered: home win, draw, away win


def encode_outcomes(results: NDArray[np.object_]) -> NDArray[np.int64]:
    """Map 'H', 'D', 'A' to 0, 1, 2."""
    codes = {outcome: code for code, outcome in enumerate(OUTCOMES)}
    return np.array([codes[result] for result in results], dtype=np.int64)


def log_loss(probs: NDArray[np.float64], outcomes: NDArray[np.int64]) -> NDArray[np.float64]:
    """Per-match negative log probability of the observed outcome."""
    chosen = probs[np.arange(len(outcomes)), outcomes]
    return -np.log(np.clip(chosen, 1e-15, 1.0))


def brier_score(probs: NDArray[np.float64], outcomes: NDArray[np.int64]) -> NDArray[np.float64]:
    """Per-match multiclass Brier score, summed over outcomes (range 0 to 2)."""
    return ((probs - np.eye(3)[outcomes]) ** 2).sum(axis=1)


def ranked_probability_score(
    probs: NDArray[np.float64],
    outcomes: NDArray[np.int64],
) -> NDArray[np.float64]:
    r"""Per-match Ranked Probability Score for ordered 1X2 outcomes.

    With ``r = 3`` outcomes ordered home < draw < away, forecast ``p`` and one-hot
    observation ``e``::

        RPS = 1 / (r - 1) * sum_{i=1}^{r-1} ( sum_{j=1}^{i} (p_j - e_j) )^2

    It compares CUMULATIVE distributions, so when the home side wins, probability placed
    on a draw is penalised less than the same probability placed on an away win. Log
    loss and Brier ignore this ordering.

    Args:
        probs: Forecasts, shape ``(M, 3)``, columns ordered home, draw, away.
        outcomes: Observed classes, shape ``(M,)``: 0 = home, 1 = draw, 2 = away.

    Returns:
        Scores, shape ``(M,)``, each in ``[0, 1]``; lower is better. Averaging is left
        to the caller.

    Raises:
        ValueError: if ``probs`` is not ``(M, 3)``, lengths differ, an outcome is not in
            ``{0, 1, 2}``, any probability is non-finite or outside ``[0, 1]``, or a row
            does not sum to 1 within ``1e-6``.

    Edge cases:
        * A certain, correct forecast scores exactly 0.
        * A certain home forecast scores 1 if away wins but 0.5 if it is a draw.
        * ``M = 0`` returns an empty array.
    """
    probs, outcomes = np.asarray(probs, dtype=np.float64), np.asarray(outcomes)
    _check_forecasts(probs, outcomes)
    gaps = np.cumsum(probs - np.eye(3)[outcomes.astype(np.int64)], axis=1)[:, :-1]
    return (gaps**2).sum(axis=1) / 2


def _check_forecasts(probs: NDArray[np.float64], outcomes: NDArray[np.int64]) -> None:
    if probs.ndim != 2 or probs.shape[1] != 3 or outcomes.shape != (len(probs),):
        raise ValueError("probs must be (M, 3) with one outcome per row")
    if not np.isin(outcomes, (0, 1, 2)).all():
        raise ValueError("outcomes must be 0, 1 or 2")
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
        raise ValueError("probabilities must be finite and within [0, 1]")
    if (np.abs(probs.sum(axis=1) - 1) > 1e-6).any():
        raise ValueError("every row of probabilities must sum to 1")
