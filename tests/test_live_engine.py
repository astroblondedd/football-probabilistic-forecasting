"""Specification tests for live_inplay_probabilities."""

from __future__ import annotations

from dataclasses import astuple, replace

import numpy as np
import pytest

from src.models.live_engine import LiveProbabilities, LiveStats, live_inplay_probabilities


STATE = {
    "pre_match_lambda": 1.6, "pre_match_mu": 1.1, "minute": 0.0, "score_home": 0, "score_away": 0,
    "red_cards_home": 0, "red_cards_away": 0, "live_stats": None,
}  # fmt: skip
SCORES = [(0, 0), (1, 0), (0, 1), (2, 2), (0, 3)]


def live(**changes) -> LiveProbabilities:
    return live_inplay_probabilities(**(STATE | changes))


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, (0.4895735371, 0.2489109806, 0.2615154822, 0.5063755089, 0.4936244911)),
        ({"minute": 60, "score_home": 1, "score_away": 1}, (0.3128099887, 0.4900491210, 0.1971408904, 0.5934303403, 0.4065696597)),
        ({"minute": 45, "red_cards_home": 1}, (0.2457698400, 0.4130168413, 0.3412133187, 0.1256485841, 0.8743514159)),
        ({"minute": 70, "score_away": 1, "red_cards_away": 1, "live_stats": LiveStats(2.4, 0.5)}, (0.0911109132, 0.2822178787, 0.6266712081, 0.1537767345, 0.8462232655)),
    ],
)
def test_reference_values(changes, expected):
    result = live(**changes)
    assert isinstance(result, LiveProbabilities)
    assert astuple(result) == pytest.approx(expected, abs=1e-8)


def test_kickoff_equals_the_pre_match_poisson_forecast():
    result = live()
    total = STATE["pre_match_lambda"] + STATE["pre_match_mu"]
    under = np.exp(-total) * (1 + total + total**2 / 2)
    assert result.under_2_5 == pytest.approx(under)
    assert result.home > result.away  # the higher rate is the favourite


def test_kickoff_xg_of_zero_changes_nothing():
    assert astuple(live(live_stats=LiveStats(0.0, 0.0))) == pytest.approx(astuple(live()))


@pytest.mark.parametrize(
    ("score", "outcome"), [((1, 0), "home"), ((2, 2), "draw"), ((0, 3), "away"), ((0, 0), "draw")]
)
def test_full_time_is_certain(score, outcome):
    result = live(minute=90, score_home=score[0], score_away=score[1], red_cards_home=1, live_stats=LiveStats(3, 1))
    for name in ("home", "draw", "away"):
        assert getattr(result, name) == (1.0 if name == outcome else 0.0)
    assert result.over_2_5 == (1.0 if sum(score) > 2 else 0.0)


@pytest.mark.parametrize("minute", [0, 1, 37.5, 45, 70, 89, 90])
@pytest.mark.parametrize("score", SCORES)
def test_probabilities_are_valid(minute, score):
    result = live(minute=minute, score_home=score[0], score_away=score[1], live_stats=LiveStats(1.2, 0.4))
    assert result.home + result.draw + result.away == pytest.approx(1.0, abs=1e-9)
    assert result.over_2_5 + result.under_2_5 == pytest.approx(1.0, abs=1e-9)
    assert all(-1e-12 <= value <= 1.0 + 1e-12 for value in astuple(result))


@pytest.mark.parametrize("minute", [0, 30, 60, 85])
@pytest.mark.parametrize("score", SCORES)
def test_red_card_always_hurts_the_team_that_receives_it(minute, score):
    base = {"minute": minute, "score_home": score[0], "score_away": score[1]}
    home = [live(**base, red_cards_home=cards) for cards in range(4)]
    away = [live(**base, red_cards_away=cards) for cards in range(4)]
    assert (np.diff([p.home for p in home]) < 0).all() and (np.diff([p.away for p in home]) > 0).all()
    assert (np.diff([p.away for p in away]) < 0).all() and (np.diff([p.home for p in away]) > 0).all()


def test_lead_becomes_safer_as_time_passes():
    home = [live(minute=minute, score_home=1).home for minute in range(0, 91, 10)]
    assert (np.diff(home) > 0).all()


def test_goalless_draw_and_under_become_likelier_as_time_passes():
    results = [live(minute=minute) for minute in range(0, 91, 10)]
    assert (np.diff([p.draw for p in results]) > 0).all()
    assert (np.diff([p.under_2_5 for p in results]) > 0).all()


def test_goal_helps_the_scorer():
    assert live(minute=50, score_home=1).home > live(minute=50).home
    assert live(minute=50, score_away=1).away > live(minute=50).away


@pytest.mark.parametrize("minute", [0, 45, 90])
def test_over_is_certain_after_three_goals(minute):
    assert live(minute=minute, score_home=2, score_away=1).over_2_5 == pytest.approx(1.0)


def test_xg_pace_moves_the_forecast_only_when_it_differs_from_expectation():
    par = LiveStats(1.6 / 2, 1.1 / 2)
    assert astuple(live(minute=45, live_stats=par)) == pytest.approx(astuple(live(minute=45)))
    dominant = live(minute=45, live_stats=replace(par, home_xg=2.5))
    assert dominant.home > live(minute=45).home
    assert dominant.over_2_5 > live(minute=45).over_2_5


def test_swapping_the_teams_mirrors_the_result():
    one = live(minute=30, score_home=1, red_cards_away=1, live_stats=LiveStats(1.0, 0.2))
    two = live(pre_match_lambda=1.1, pre_match_mu=1.6, minute=30, score_away=1, red_cards_home=1,
               live_stats=LiveStats(0.2, 1.0))  # fmt: skip
    assert (one.home, one.draw, one.away) == pytest.approx((two.away, two.draw, two.home))


@pytest.mark.parametrize(
    "changes",
    [
        {"pre_match_lambda": 0.0}, {"pre_match_mu": -1.0}, {"pre_match_mu": np.nan},
        {"minute": -1}, {"minute": 90.5}, {"minute": np.nan}, {"score_home": -1}, {"red_cards_away": -1},
        {"live_stats": LiveStats(-0.1, 0.0)}, {"live_stats": LiveStats(0.0, np.nan)},
    ],
)  # fmt: skip
def test_invalid_inputs_raise(changes):
    with pytest.raises(ValueError):
        live(**changes)
