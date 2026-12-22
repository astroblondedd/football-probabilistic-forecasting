"""Specification tests for ranked_probability_score and devig_closing_odds."""

from __future__ import annotations

import numpy as np
import pytest

from src.eval.market import devig_closing_odds
from src.eval.metrics import ranked_probability_score


ODDS = np.array([[1.5, 4.2, 7.0], [2.6, 3.3, 2.8], [12.0, 6.5, 1.22]])


class TestRankedProbabilityScore:
    @pytest.mark.parametrize(
        ("probs", "outcome", "expected"),
        [
            ([1, 0, 0], 0, 0.0),
            ([1, 0, 0], 1, 0.5),
            ([1, 0, 0], 2, 1.0),
            ([0, 1, 0], 0, 0.5),
            ([0.5, 0.3, 0.2], 0, 0.145),
            ([0.5, 0.3, 0.2], 1, 0.145),
            ([0.5, 0.3, 0.2], 2, 0.445),
            ([1 / 3, 1 / 3, 1 / 3], 1, 1 / 9),
        ],
    )
    def test_known_values(self, probs, outcome, expected):
        score = ranked_probability_score(np.array([probs], dtype=float), np.array([outcome]))
        assert score.shape == (1,)
        assert score[0] == pytest.approx(expected)

    def test_ordering_rewards_near_misses(self):
        near, far = np.array([[0.5, 0.5, 0.0]]), np.array([[0.5, 0.0, 0.5]])
        home = np.array([0])
        assert ranked_probability_score(near, home)[0] < ranked_probability_score(far, home)[0]

    def test_vectorised_scores_match_single_rows(self):
        rng = np.random.default_rng(0)
        probs, outcomes = rng.dirichlet([2, 1, 1], 50), rng.integers(0, 3, 50)
        together = ranked_probability_score(probs, outcomes)
        alone = [ranked_probability_score(probs[[i]], outcomes[[i]])[0] for i in range(50)]
        np.testing.assert_allclose(together, alone)
        assert ((together >= 0) & (together <= 1)).all()

    def test_home_away_symmetry(self):
        probs = np.array([[0.6, 0.25, 0.15]])
        forward = ranked_probability_score(probs, np.array([0]))
        np.testing.assert_allclose(forward, ranked_probability_score(probs[:, ::-1], np.array([2])))

    def test_is_proper(self):
        """Expected score is minimised by reporting the true probabilities."""
        truth = np.array([0.45, 0.27, 0.28])
        outcomes = np.arange(3)

        def expected(forecast):
            return truth @ ranked_probability_score(np.tile(forecast, (3, 1)), outcomes)

        for other in ([0.5, 0.25, 0.25], [0.4, 0.3, 0.3], [1 / 3, 1 / 3, 1 / 3]):
            assert expected(truth) < expected(np.array(other))

    def test_empty_input(self):
        assert ranked_probability_score(np.empty((0, 3)), np.array([], dtype=int)).shape == (0,)

    @pytest.mark.parametrize(
        ("probs", "outcomes"),
        [
            ([[0.5, 0.5]], [0]),
            ([[0.5, 0.3, 0.2]], [0, 1]),
            ([[0.5, 0.3, 0.2]], [3]),
            ([[0.5, 0.3, 0.2]], [-1]),
            ([[0.5, 0.3, 0.3]], [0]),
            ([[1.2, -0.1, -0.1]], [0]),
            ([[np.nan, 0.5, 0.5]], [0]),
        ],
    )
    def test_invalid_inputs_raise(self, probs, outcomes):
        with pytest.raises(ValueError):
            ranked_probability_score(np.array(probs, dtype=float), np.array(outcomes))


class TestDevigClosingOdds:
    @pytest.mark.parametrize(
        ("method", "expected"),
        [
            ("multiplicative", [7 / 11, 5 / 22, 3 / 22]),
            ("power", [0.65185369, 0.21989306, 0.12825325]),
        ],
    )
    def test_reference_values(self, method, expected):
        np.testing.assert_allclose(devig_closing_odds(ODDS[:1], method)[0], expected, atol=1e-7)

    @pytest.mark.parametrize("method", ["power", "multiplicative"])
    def test_rows_sum_to_one_and_keep_their_order(self, method):
        probs = devig_closing_odds(ODDS, method)
        assert probs.shape == ODDS.shape
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-9)
        np.testing.assert_array_equal(probs.argsort(axis=1), (1 / ODDS).argsort(axis=1))

    def test_power_uses_one_exponent_per_row(self):
        exponents = np.log(devig_closing_odds(ODDS, "power")) / np.log(1 / ODDS)
        np.testing.assert_allclose(exponents, exponents[:, :1] * np.ones(3), rtol=1e-7)
        assert (exponents > 1).all()

    def test_power_is_the_default(self):
        np.testing.assert_allclose(devig_closing_odds(ODDS), devig_closing_odds(ODDS, "power"))

    def test_power_shrinks_longshots_more(self):
        power, simple = (devig_closing_odds(ODDS, method) for method in ("power", "multiplicative"))
        assert power[0, 2] < simple[0, 2]
        assert power[0, 0] > simple[0, 0]

    @pytest.mark.parametrize("method", ["power", "multiplicative"])
    def test_fair_odds_are_unchanged(self, method):
        np.testing.assert_allclose(devig_closing_odds(np.array([[2.0, 4.0, 4.0]]), method), [[0.5, 0.25, 0.25]])

    @pytest.mark.parametrize("method", ["power", "multiplicative"])
    def test_underround_is_allowed(self, method):
        probs = devig_closing_odds(np.array([[2.2, 4.0, 4.4]]), method)
        assert probs.sum() == pytest.approx(1.0)

    @pytest.mark.parametrize("method", ["power", "multiplicative"])
    def test_missing_price_gives_a_nan_row_without_dropping_it(self, method):
        odds = ODDS.copy()
        odds[1, 1] = np.nan
        probs = devig_closing_odds(odds, method)
        assert np.isnan(probs[1]).all()
        assert np.isfinite(probs[[0, 2]]).all()

    def test_empty_input_and_no_mutation(self):
        assert devig_closing_odds(np.empty((0, 3))).shape == (0, 3)
        original = ODDS.copy()
        devig_closing_odds(ODDS)
        np.testing.assert_array_equal(ODDS, original)

    def test_invalid_inputs_raise(self):
        for odds, method in ((ODDS[:, :2], "power"), (np.array([[1.0, 3.0, 4.0]]), "power"), (ODDS, "shin")):
            with pytest.raises(ValueError):
                devig_closing_odds(odds, method)
