"""In-play match probabilities."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import poisson

MATCH_MINUTES = 90.0
RED_CARD_OWN = 0.67  # scoring-rate multiplier per red card for the team that lost a player
RED_CARD_OPPONENT = 1.25  # scoring-rate multiplier per red card for its opponent
XG_PRIOR = 4.0  # expected goals' worth of trust placed in the pre-match rates
MAX_REMAINING_GOALS = 15
TOTAL_LINE = 2.5


@dataclass(frozen=True)
class LiveStats:
    """Expected goals accumulated so far. The two values are always observed together."""

    home_xg: float
    away_xg: float


@dataclass(frozen=True)
class LiveProbabilities:
    """Full-time outcome probabilities given the current state of the match."""

    home: float
    draw: float
    away: float
    over_2_5: float
    under_2_5: float


def live_inplay_probabilities(
    pre_match_lambda: float,
    pre_match_mu: float,
    minute: float,
    score_home: int,
    score_away: int,
    red_cards_home: int,
    red_cards_away: int,
    live_stats: LiveStats | None,
) -> LiveProbabilities:
    r"""Full-time 1X2 and over/under 2.5 probabilities at any point of a match.

    Goals still to come are modelled as two independent Poisson variables whose means are
    the pre-match rates, scaled by three things.

    1. Time left, with ``T = 90``::

        f = (T - minute) / T

    2. Red cards, with ``r_h, r_a`` the cards so far, ``a = RED_CARD_OWN`` and
       ``b = RED_CARD_OPPONENT``::

        R_h = a^r_h * b^r_a            R_a = a^r_a * b^r_h

    3. Pace: chances created against chances expected by now, shrunk towards 1 by
       ``kappa = XG_PRIOR``. Both factors are exactly 1 if ``live_stats`` is None::

        S_h = (kappa + home_xg) / (kappa + pre_match_lambda * minute / T)
        S_a = (kappa + away_xg) / (kappa + pre_match_mu     * minute / T)

    Remaining goals::

        X ~ Poisson(pre_match_lambda * f * R_h * S_h)
        Y ~ Poisson(pre_match_mu     * f * R_a * S_a)        X, Y independent

    With final scores ``H = score_home + X`` and ``A = score_away + Y``::

        home = P(H > A)      draw = P(H = A)      away = P(H < A)
        over_2_5 = P(H + A > 2.5)                 under_2_5 = 1 - over_2_5

    Truncate X and Y at ``MAX_REMAINING_GOALS`` and renormalise the joint distribution so
    it sums to 1.

    Args:
        pre_match_lambda: Expected home goals over 90 minutes, ``> 0``.
        pre_match_mu: Expected away goals over 90 minutes, ``> 0``.
        minute: Minutes played, in ``[0, 90]``. The caller maps stoppage time below 90
            while play continues; 90 means the match is over.
        score_home, score_away: Current goals, ``>= 0``.
        red_cards_home, red_cards_away: Red cards so far, ``>= 0``.
        live_stats: xG so far, or None when the feed does not provide it.

    Returns:
        ``LiveProbabilities`` of Python floats in ``[0, 1]``. The three outcomes sum to 1,
        and so do over and under.

    Raises:
        ValueError: if a rate is not finite and positive, ``minute`` is outside
            ``[0, 90]``, a score or card count is negative, or any xG is negative or
            non-finite.

    Edge cases:
        * ``minute = 0``, 0-0, no cards: the plain pre-match Poisson forecast.
        * ``minute = 90``: both means are 0, so the current result has probability
          exactly 1.
        * Three or more goals already scored: ``over_2_5`` is 1 at any minute.
        * A red card must always hurt the team that receives it, at any score.
    """
    _check_state(pre_match_lambda, pre_match_mu, minute, (score_home, score_away, red_cards_home, red_cards_away))
    played = minute / MATCH_MINUTES
    home_mean = pre_match_lambda * (1 - played) * RED_CARD_OWN**red_cards_home * RED_CARD_OPPONENT**red_cards_away
    away_mean = pre_match_mu * (1 - played) * RED_CARD_OWN**red_cards_away * RED_CARD_OPPONENT**red_cards_home
    if live_stats is not None:
        home_mean *= _pace(live_stats.home_xg, pre_match_lambda * played)
        away_mean *= _pace(live_stats.away_xg, pre_match_mu * played)

    goals = np.arange(MAX_REMAINING_GOALS + 1)
    joint = np.outer(poisson.pmf(goals, home_mean), poisson.pmf(goals, away_mean))
    joint /= joint.sum()
    home_final, away_final = np.meshgrid(score_home + goals, score_away + goals, indexing="ij")
    over = float(joint[home_final + away_final > TOTAL_LINE].sum())
    return LiveProbabilities(
        home=float(joint[home_final > away_final].sum()),
        draw=float(joint[home_final == away_final].sum()),
        away=float(joint[home_final < away_final].sum()),
        over_2_5=over,
        under_2_5=1.0 - over,
    )


def _pace(xg: float, expected: float) -> float:
    """Chances created against chances expected by now, shrunk towards 1."""
    if not math.isfinite(xg) or xg < 0:
        raise ValueError("live xG must be finite and not negative")
    return (XG_PRIOR + xg) / (XG_PRIOR + expected)


def _check_state(home_rate: float, away_rate: float, minute: float, counts: tuple[int, ...]) -> None:
    if not all(math.isfinite(rate) and rate > 0 for rate in (home_rate, away_rate)):
        raise ValueError("pre-match rates must be finite and positive")
    if not 0 <= minute <= MATCH_MINUTES:  # also rejects NaN
        raise ValueError(f"minute must be within [0, {MATCH_MINUTES:.0f}]")
    if min(counts) < 0:
        raise ValueError("scores and red cards must not be negative")
