"""The Dixon-Coles objective."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln

MIN_TAU = 1e-10


def dixon_coles_neg_log_likelihood(
    params: NDArray[np.float64],
    home_idx: NDArray[np.int64],
    away_idx: NDArray[np.int64],
    home_goals: NDArray[np.int64],
    away_goals: NDArray[np.int64],
    home_xg: NDArray[np.float64],
    away_xg: NDArray[np.float64],
    days_ago: NDArray[np.float64],
    n_teams: int,
    xi: float,
    w: float,
    lambda_0: float,
) -> float:
    r"""Time-decayed, xG-blended, L2-regularised Dixon-Coles negative log-likelihood.

    Suitable as ``fun`` for ``scipy.optimize.minimize(fun, x0, args=(...))``.

    Parameter vector, length ``2 * n_teams + 3``::

        params = [alpha_0 .. alpha_{n-1},   attack strengths
                  beta_0  .. beta_{n-1},    defence strengths (higher = better)
                  mu, gamma, rho]           intercept, home advantage, low-score term

    Scoring rates for match m, home team i against away team j::

        lambda_m = exp(mu + gamma + alpha_i - beta_j)      home
        nu_m     = exp(mu         + alpha_j - beta_i)      away

    xG-blended targets, with x and y the actual home and away goals::

        x~ = (1 - w) * x + w * home_xg
        y~ = (1 - w) * y + w * away_xg

    Per-match log-likelihood (Poisson extended to real targets with lgamma)::

        l_m = log tau(x, y)
              + x~ * log(lambda) - lambda - lgamma(x~ + 1)
              + y~ * log(nu)     - nu     - lgamma(y~ + 1)

    Low-score correction, evaluated on the ACTUAL integer goals, never the blend::

        tau(0, 0) = 1 - lambda * nu * rho
        tau(0, 1) = 1 + lambda * rho
        tau(1, 0) = 1 + nu * rho
        tau(1, 1) = 1 - rho
        tau(x, y) = 1  otherwise

    Objective::

        NLL = - sum_m exp(-xi * days_ago_m) * l_m
              + lambda_0 * ( sum_i alpha_i^2 + sum_i beta_i^2 )

    Args:
        params: Parameter vector laid out as above.
        home_idx, away_idx: Team indices in ``[0, n_teams)``, shape ``(M,)``.
        home_goals, away_goals: Actual goals, shape ``(M,)``.
        home_xg, away_xg: Expected goals, shape ``(M,)``.
        days_ago: Days from each match to the forecast date, ``>= 0``.
        n_teams: Number of teams.
        xi: Daily decay rate, ``>= 0``. 0 weights all matches equally.
        w: Blend weight in ``[0, 1]``. 0 is classic Dixon-Coles, 1 is pure xG.
        lambda_0: L2 penalty, ``>= 0``. Applies to alpha and beta ONLY.

    Returns:
        The objective as a finite Python ``float``.

    Raises:
        ValueError: if ``params`` has the wrong length, ``w`` is outside ``[0, 1]``,
            ``xi`` or ``lambda_0`` is negative, any ``days_ago`` is negative (a future
            match, i.e. leakage), or any xG value is non-finite.

    Edge cases:
        * tau can be <= 0 for extreme parameters the optimiser may probe. Clip it at
          ``1e-10`` before the log so the objective stays finite.
        * The penalty is not time-decayed and not divided by M.
        * With zero matches, return only the penalty.
        * Keep it vectorised: the optimiser calls this thousands of times.
    """
    params = np.asarray(params, dtype=np.float64)
    if len(params) != 2 * n_teams + 3:
        raise ValueError(f"params must have length {2 * n_teams + 3}")
    if not 0 <= w <= 1 or xi < 0 or lambda_0 < 0:
        raise ValueError("w must be in [0, 1]; xi and lambda_0 must not be negative")
    if (np.asarray(days_ago) < 0).any():
        raise ValueError("days_ago is negative: a match after the forecast date would leak")
    if not (np.isfinite(home_xg).all() and np.isfinite(away_xg).all()):
        raise ValueError("xG values must be finite")

    attack, defence = params[:n_teams], params[n_teams : 2 * n_teams]
    mu, gamma, rho = params[-3:]
    log_home = mu + gamma + attack[home_idx] - defence[away_idx]
    log_away = mu + attack[away_idx] - defence[home_idx]
    home_rate, away_rate = np.exp(log_home), np.exp(log_away)
    log_likelihood = (
        np.log(np.maximum(_low_score_tau(home_goals, away_goals, home_rate, away_rate, rho), MIN_TAU))
        + _poisson_log_density((1 - w) * home_goals + w * home_xg, log_home, home_rate)
        + _poisson_log_density((1 - w) * away_goals + w * away_xg, log_away, away_rate)
    )
    penalty = lambda_0 * ((attack**2).sum() + (defence**2).sum())
    return float(penalty - (np.exp(-xi * days_ago) * log_likelihood).sum())


def _low_score_tau(
    home_goals: NDArray[np.int64],
    away_goals: NDArray[np.int64],
    home_rate: NDArray[np.float64],
    away_rate: NDArray[np.float64],
    rho: float,
) -> NDArray[np.float64]:
    """Dixon-Coles correction for 0-0, 0-1, 1-0 and 1-1; 1 for any other score."""
    tau = np.ones(len(home_rate))
    home_0, home_1, away_0, away_1 = home_goals == 0, home_goals == 1, away_goals == 0, away_goals == 1
    tau = np.where(home_0 & away_0, 1 - home_rate * away_rate * rho, tau)
    tau = np.where(home_0 & away_1, 1 + home_rate * rho, tau)
    tau = np.where(home_1 & away_0, 1 + away_rate * rho, tau)
    return np.where(home_1 & away_1, 1 - rho, tau)


def _poisson_log_density(
    target: NDArray[np.float64], log_rate: NDArray[np.float64], rate: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Poisson log-density extended to non-integer targets."""
    return target * log_rate - rate - gammaln(target + 1)
