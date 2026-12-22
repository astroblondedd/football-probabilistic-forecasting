"""Specification tests for dixon_coles_neg_log_likelihood."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize

from src.models.dixon_coles_likelihood import dixon_coles_neg_log_likelihood as nll


PARAMS = np.array([0.3, -0.1, 0.05, 0.2, -0.15, 0.1, 0.1, 0.25, -0.1])


def data(**changes) -> dict:
    """Five matches between three teams; covers all four tau cells and one 3-2."""
    base = {
        "home_idx": np.array([0, 1, 2, 0, 1]),
        "away_idx": np.array([1, 2, 0, 2, 0]),
        "home_goals": np.array([0, 0, 1, 1, 3]),
        "away_goals": np.array([0, 1, 0, 1, 2]),
        "home_xg": np.array([0.8, 0.6, 1.4, 1.1, 2.2]),
        "away_xg": np.array([0.5, 1.3, 0.7, 0.9, 1.6]),
        "days_ago": np.array([0.0, 10.0, 50.0, 200.0, 400.0]),
        "n_teams": 3, "xi": 0.0, "w": 0.0, "lambda_0": 0.0,
    }  # fmt: skip
    return base | changes


def single(home: int, away: int, **changes) -> dict:
    """One match between teams 0 and 1 of a two-team league."""
    base = {
        "home_idx": np.array([0]), "away_idx": np.array([1]),
        "home_goals": np.array([home]), "away_goals": np.array([away]),
        "home_xg": np.array([1.0]), "away_xg": np.array([1.0]), "days_ago": np.array([0.0]),
        "n_teams": 2, "xi": 0.0, "w": 0.0, "lambda_0": 0.0,
    }  # fmt: skip
    return base | changes


@pytest.mark.parametrize(
    ("xi", "w", "lambda_0", "expected"),
    [
        (0.0, 0.0, 0.0, 13.83695734650981),
        (0.0, 0.6, 0.0, 12.313789852017674),
        (0.0, 1.0, 0.0, 11.76210405380213),
        (0.0019, 0.6, 3.0, 10.127113257047897),
    ],
)
def test_reference_values(xi, w, lambda_0, expected):
    value = nll(PARAMS, **data(xi=xi, w=w, lambda_0=lambda_0))
    assert isinstance(value, float)
    assert value == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    ("score", "tau"), [((0, 0), 1.1), ((0, 1), 0.9), ((1, 0), 0.9), ((1, 1), 1.1), ((2, 1), 1.0)]
)
def test_low_score_correction_cells(score, tau):
    """With both rates equal to 1 and rho = -0.1, only tau separates the two values."""
    without, with_rho = np.zeros(7), np.zeros(7)
    with_rho[-1] = -0.1
    difference = nll(without, **single(*score)) - nll(with_rho, **single(*score))
    assert difference == pytest.approx(np.log(tau))


def test_tau_uses_the_right_scoring_rate():
    """0-1 depends on the home rate and 1-0 on the away rate; easy to swap."""
    params = np.array([0.0, 0.0, 0.0, 0.0, 0.0, np.log(2.0), -0.1])  # home 2, away 1
    flat = params.copy()
    flat[-1] = 0.0
    for score, tau in (((0, 1), 1 - 0.2), ((1, 0), 1 - 0.1), ((0, 0), 1 + 0.2)):
        assert nll(flat, **single(*score)) - nll(params, **single(*score)) == pytest.approx(np.log(tau))


def test_tau_uses_actual_goals_not_the_xg_blend():
    params = np.zeros(7)
    params[-1] = -0.1
    flat = np.zeros(7)
    match = single(1, 1, w=1.0, home_xg=np.array([2.7]), away_xg=np.array([0.4]))
    assert nll(flat, **match) - nll(params, **match) == pytest.approx(np.log(1.1))


def test_zero_weight_ignores_xg():
    assert nll(PARAMS, **data()) == pytest.approx(nll(PARAMS, **data(home_xg=np.full(5, 9.0))))


def test_time_decay_halves_weight_at_the_half_life():
    xi = np.log(2) / 100
    now = nll(PARAMS[:7], **single(2, 1, xi=xi))
    later = nll(PARAMS[:7], **single(2, 1, xi=xi, days_ago=np.array([100.0])))
    assert later == pytest.approx(now / 2)


def test_ridge_penalises_attack_and_defence_only():
    base = nll(PARAMS, **data())
    penalty = 2.5 * float((PARAMS[:6] ** 2).sum())
    assert nll(PARAMS, **data(lambda_0=2.5)) - base == pytest.approx(penalty)
    # neither time-decayed nor averaged
    decayed = nll(PARAMS, **data(xi=0.01, lambda_0=2.5)) - nll(PARAMS, **data(xi=0.01))
    assert decayed == pytest.approx(penalty)


def test_stays_finite_when_tau_would_be_negative():
    params = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 0.2])
    assert np.isfinite(nll(params, **single(0, 0)))


def test_no_matches_returns_only_the_penalty():
    empty_int, empty = np.array([], dtype=int), np.array([])
    value = nll(np.ones(7), empty_int, empty_int, empty_int, empty_int, empty, empty, empty, 2, 0.0, 0.5, 2.0)
    assert value == pytest.approx(8.0)


@pytest.mark.parametrize(
    "changes",
    [
        {"w": -0.1}, {"w": 1.1}, {"xi": -1.0}, {"lambda_0": -1.0}, {"n_teams": 4},
        {"days_ago": np.array([-1.0, 0, 0, 0, 0])},
        {"home_xg": np.array([np.nan, 1, 1, 1, 1]), "w": 0.5},
    ],
)  # fmt: skip
def test_invalid_inputs_raise(changes):
    with pytest.raises(ValueError):
        nll(PARAMS, **data(**changes))


def test_inputs_are_not_modified():
    inputs, params = data(xi=0.01, w=0.5), PARAMS.copy()
    copies = {key: np.copy(value) for key, value in inputs.items()}
    nll(params, **inputs)
    np.testing.assert_array_equal(params, PARAMS)
    for key, value in copies.items():
        np.testing.assert_array_equal(inputs[key], value)


def test_optimiser_recovers_simulated_strengths():
    rng = np.random.default_rng(3)
    n, attack = 6, np.array([0.4, 0.2, 0.1, -0.1, -0.2, -0.4])
    defence = np.array([0.3, -0.2, 0.1, 0.0, 0.1, -0.3])
    home = rng.integers(0, n, 6000)
    away = (home + rng.integers(1, n, 6000)) % n
    home_rate = np.exp(0.1 + 0.25 + attack[home] - defence[away])
    away_rate = np.exp(0.1 + attack[away] - defence[home])
    goals = rng.poisson(home_rate), rng.poisson(away_rate)
    args = (home, away, *goals, home_rate, away_rate, np.zeros(6000), n, 0.0, 0.0, 0.01)
    fit = minimize(nll, np.zeros(2 * n + 3), args=args, method="L-BFGS-B")
    np.testing.assert_allclose(fit.x[:n], attack, atol=0.08)
    np.testing.assert_allclose(fit.x[n : 2 * n], defence, atol=0.08)
    assert fit.x[-2] == pytest.approx(0.25, abs=0.06)
