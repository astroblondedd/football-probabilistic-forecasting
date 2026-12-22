"""Connect live match states and prices to the in-play goal model."""

from __future__ import annotations

import numpy as np

from app.api.domain import Forecast, MarketOdds, MatchState
from app.api.goal_rates import implied_goal_rates
from src.eval.market import devig_closing_odds
from src.models.live_engine import LiveProbabilities, LiveStats, live_inplay_probabilities

OUTCOMES = ("home", "draw", "away")
# Recent Premier League matches last about 97 minutes including second-half stoppage time.
EXPECTED_LENGTH = 97.0
MIN_REMAINING = 2.0  # minutes still assumed to come for as long as the match is live
# Added to every simulated probability before pricing, which limits prices to about 500 while
# keeping their order. A hard floor would give two unlikely outcomes the same price.
LONGSHOT_CUSHION = 0.002
XG_PER_SHOT = 0.115  # Premier League average in 2019-20 and 2020-21


def model_minute(state: MatchState) -> float:
    """Match clock on the in-play model's 0-90 scale, where 90 means the match is over.

    The clock is stretched over the expected real length, so at 90' there are still about
    seven minutes to play. Only the final whistle removes all remaining time.
    """
    if state.status == "finished":
        return 90.0
    if state.status in ("scheduled", "postponed"):
        return 0.0
    remaining = max(EXPECTED_LENGTH - state.clock, MIN_REMAINING)
    return 90.0 * (1.0 - remaining / EXPECTED_LENGTH)


def live_forecast(forecast: Forecast, state: MatchState, use_stats: bool = True) -> LiveProbabilities:
    """Full-time probabilities given time left, score, red cards and chances created so far."""
    return live_inplay_probabilities(
        forecast.home_rate, forecast.away_rate, model_minute(state), state.score_home, state.score_away,
        state.home_stats.red_cards, state.away_stats.red_cards, _live_stats(state) if use_stats else None,
    )  # fmt: skip


def _live_stats(state: MatchState) -> LiveStats | None:
    """xG so far, estimated from the shot count when the feed has no xG."""
    home, away = state.home_stats, state.away_stats
    if home.xg is not None and away.xg is not None:
        return LiveStats(home.xg, away.xg)
    if home.shots is not None and away.shots is not None:
        return LiveStats(home.shots * XG_PER_SHOT, away.shots * XG_PER_SHOT)
    return None


def fair_probabilities(odds: MarketOdds) -> list[float] | None:
    """De-vigged prices, or None until ``devig_closing_odds`` is implemented."""
    try:
        return devig_closing_odds(np.array([[odds.home, odds.draw, odds.away]]))[0].tolist()
    except NotImplementedError:
        return None


def simulated_market(closing: MarketOdds, state: MatchState) -> MarketOdds | None:
    """In-play prices implied by real closing odds, for replays where none were recorded.

    The closing prices are turned into goal rates, moved through the same in-play model as
    the forecast (without shots or xG), and the original margin is put back.
    """
    quoted = [1 / closing.home, 1 / closing.draw, 1 / closing.away]
    fair = fair_probabilities(closing) or quoted
    rates = implied_goal_rates(*fair)
    live = live_forecast(Forecast(*fair, *rates), state, use_stats=False)
    margin = sum(quoted)
    # Prices are floored at 1.01, the shortest a bookmaker offers.
    prices = [max(1.01, 1 / ((p + LONGSHOT_CUSHION) * margin)) for p in (live.home, live.draw, live.away)]
    return MarketOdds(*prices, source="Simulated from closing odds")
