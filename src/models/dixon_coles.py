"""Fit and predict wrapper around the user's Dixon-Coles objective."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.stats import poisson

from src.config import DC_L2, DC_MAX_GOALS, DC_XG_WEIGHT, DC_XI
from src.models.dixon_coles_likelihood import dixon_coles_neg_log_likelihood

LOGGER = logging.getLogger(__name__)
RHO_BOUNDS = (-0.2, 0.2)


@dataclass
class DixonColesModel:
    """Dixon-Coles over a fixed team list.

    A team without matches in the training window keeps attack = defence = 0, the
    league average, because of the L2 penalty.
    """

    teams: list[str]
    xi: float = DC_XI
    w: float = DC_XG_WEIGHT
    lambda_0: float = DC_L2
    params_: NDArray[np.float64] | None = field(default=None, repr=False)

    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp) -> DixonColesModel:
        """Fit on matches before ``as_of``, warm-starting from the previous fit."""
        n_teams = len(self.teams)
        days_ago = (as_of - matches["kickoff"]) / pd.Timedelta(days=1)
        data = (
            self._index(matches["home_team"]),
            self._index(matches["away_team"]),
            matches["home_goals"].to_numpy(np.int64),
            matches["away_goals"].to_numpy(np.int64),
            _fill_xg(matches, "home"),
            _fill_xg(matches, "away"),
            days_ago.to_numpy(np.float64),
        )
        start = self.params_ if self.params_ is not None else _initial_params(n_teams)
        bounds = [(-3.0, 3.0)] * (2 * n_teams + 2) + [RHO_BOUNDS]
        solution = minimize(
            dixon_coles_neg_log_likelihood,
            start,
            args=(*data, n_teams, self.xi, self.w, self.lambda_0),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 200, "maxfun": 100_000},
        )
        if not solution.success:
            LOGGER.warning("Dixon-Coles did not converge: %s", solution.message)
        self.params_ = solution.x
        return self

    def predict_proba(self, matches: pd.DataFrame) -> NDArray[np.float64]:
        """1X2 probabilities from the corrected score matrix of each match."""
        if self.params_ is None:
            raise RuntimeError("Call fit before predict_proba")
        n_teams = len(self.teams)
        attack, defence = self.params_[:n_teams], self.params_[n_teams : 2 * n_teams]
        mu, gamma, rho = self.params_[-3:]
        home, away = self._index(matches["home_team"]), self._index(matches["away_team"])
        home_rate = np.exp(mu + gamma + attack[home] - defence[away])
        away_rate = np.exp(mu + attack[away] - defence[home])
        return outcome_probabilities(home_rate, away_rate, rho)

    def _index(self, names: pd.Series) -> NDArray[np.int64]:
        return pd.Index(self.teams).get_indexer(names).astype(np.int64)


def outcome_probabilities(
    home_rate: NDArray[np.float64], away_rate: NDArray[np.float64], rho: float
) -> NDArray[np.float64]:
    """Sum the low-score-corrected score matrix into home, draw and away."""
    goals = np.arange(DC_MAX_GOALS + 1)
    home_pmf = poisson.pmf(goals, home_rate[:, None])
    away_pmf = poisson.pmf(goals, away_rate[:, None])
    matrix = home_pmf[:, :, None] * away_pmf[:, None, :]
    matrix[:, 0, 0] *= 1 - home_rate * away_rate * rho
    matrix[:, 0, 1] *= 1 + home_rate * rho
    matrix[:, 1, 0] *= 1 + away_rate * rho
    matrix[:, 1, 1] *= 1 - rho
    matrix = np.clip(matrix, 0.0, None)
    difference = goals[:, None] - goals[None, :]
    probs = np.stack(
        [matrix[:, mask].sum(axis=1) for mask in (difference > 0, difference == 0, difference < 0)],
        axis=1,
    )
    return probs / probs.sum(axis=1, keepdims=True)


def _initial_params(n_teams: int) -> NDArray[np.float64]:
    params = np.zeros(2 * n_teams + 3)
    params[-3:] = (0.2, 0.2, -0.05)
    return params


def _fill_xg(matches: pd.DataFrame, side: str) -> NDArray[np.float64]:
    """Use actual goals where xG is missing. The audit reports any such match."""
    return matches[f"{side}_xg"].fillna(matches[f"{side}_goals"]).to_numpy(np.float64)
