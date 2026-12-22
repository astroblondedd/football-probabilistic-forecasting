"""Convert a 1X2 forecast into the goal rates the in-play model needs."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import poisson

from src.models.dixon_coles import outcome_probabilities

RATE_BOUNDS = (0.15, 5.0)
# 1X2 probabilities say little about total goals. Inferring totals from them alone predicted
# over/under 2.5 worse than a constant, so the total is pulled towards the league average.
LEAGUE_AVERAGE_GOALS = 2.85
TOTAL_PULL = 0.1


@lru_cache(maxsize=1024)
def implied_goal_rates(home: float, draw: float, away: float) -> tuple[float, float]:
    """Independent Poisson rates whose 1X2 probabilities best fit the given ones.

    Works for raw bookmaker prices too: least squares spreads the margin across outcomes.
    """
    target = np.array([home, draw, away])

    def residual(log_rates: np.ndarray) -> np.ndarray:
        rates = np.exp(log_rates)
        outcome_error = outcome_probabilities(rates[:1], rates[1:], rho=0.0)[0] - target
        return np.append(outcome_error, TOTAL_PULL * np.log(rates.sum() / LEAGUE_AVERAGE_GOALS))

    fit = least_squares(residual, np.log([1.5, 1.2]), bounds=tuple(np.log(RATE_BOUNDS)))
    home_rate, away_rate = np.exp(fit.x)
    return float(home_rate), float(away_rate)


def over_probability(home_rate: float, away_rate: float, line: float = 2.5) -> float:
    """Pre-match probability of more than ``line`` goals."""
    return float(poisson.sf(np.floor(line), home_rate + away_rate))
