"""Turning closing odds into probabilities."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

MAX_NEWTON_STEPS = 100


def devig_closing_odds(
    odds: NDArray[np.float64],
    method: Literal["power", "multiplicative"] = "power",
) -> NDArray[np.float64]:
    r"""Remove the bookmaker margin from decimal 1X2 odds.

    Raw implied probabilities are ``q_i = 1 / o_i``; the overround is ``sum_i q_i - 1``.

    ``multiplicative``::

        p_i = q_i / sum_j q_j

    ``power``: find the row's exponent ``k > 0`` such that::

        sum_i q_i^k = 1,      p_i = q_i^k

    ``f(k) = sum_i q_i^k - 1`` is strictly decreasing because every ``q_i < 1``, so the
    root is unique. An overround gives ``k > 1``, which shrinks longshots by more than
    favourites (the favourite-longshot bias); the multiplicative method cannot.

    Args:
        odds: Decimal odds, shape ``(M, 3)``, columns ordered home, draw, away.
        method: ``"power"`` or ``"multiplicative"``.

    Returns:
        Probabilities, shape ``(M, 3)``. Each complete row sums to 1 within ``1e-9``.

    Raises:
        ValueError: if the shape is not ``(M, 3)``, the method is unknown, or any
            non-NaN price is ``<= 1``.

    Edge cases:
        * A row with any NaN price returns a row of three NaNs. Never drop the row.
        * Fair odds (no margin) come back unchanged: ``k = 1``.
        * Underround rows (``sum q < 1``) are valid and give ``k < 1``.
        * ``M = 0`` returns an array of shape ``(0, 3)``.
        * The input array must not be modified.
    """
    odds = np.asarray(odds, dtype=np.float64)
    if odds.ndim != 2 or odds.shape[1] != 3:
        raise ValueError("odds must have shape (M, 3)")
    if method not in ("power", "multiplicative"):
        raise ValueError(f"unknown method: {method}")
    if (odds <= 1).any():
        raise ValueError("decimal odds must be greater than 1")
    implied = 1 / odds
    if method == "multiplicative":
        return implied / implied.sum(axis=1, keepdims=True)
    fair = np.full_like(implied, np.nan)
    complete = np.isfinite(implied).all(axis=1)
    fair[complete] = implied[complete] ** _power_exponents(implied[complete])[:, None]
    return fair


def _power_exponents(implied: NDArray[np.float64]) -> NDArray[np.float64]:
    """Solve ``sum_i q_i^k = 1`` for every row with Newton's method.

    The left side is convex and decreasing in k, so Newton cannot overshoot: after at most
    one step to the left of the root it climbs towards it monotonically.
    """
    exponents = np.ones(len(implied))
    logs = np.log(implied)
    for _ in range(MAX_NEWTON_STEPS):
        powers = implied ** exponents[:, None]
        excess = powers.sum(axis=1) - 1
        if (np.abs(excess) < 1e-13).all():
            return exponents
        exponents = exponents - excess / (powers * logs).sum(axis=1)
    raise ArithmeticError("power de-vigging did not converge")
