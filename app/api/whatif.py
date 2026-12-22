"""What-if simulator: apply hypothetical goals and red cards to the current state."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any

from pydantic import BaseModel, Field

from app.api.domain import Forecast, MatchState
from app.api.inplay import live_forecast


class Scenario(BaseModel):
    """Changes added on top of the current match state."""

    home_goals: int = Field(default=0, ge=0, le=5)
    away_goals: int = Field(default=0, ge=0, le=5)
    home_reds: int = Field(default=0, ge=0, le=4)
    away_reds: int = Field(default=0, ge=0, le=4)


def apply_scenario(state: MatchState, scenario: Scenario) -> MatchState:
    home, away = state.home_stats, state.away_stats
    return replace(
        state,
        score_home=state.score_home + scenario.home_goals,
        score_away=state.score_away + scenario.away_goals,
        home_stats=replace(home, red_cards=home.red_cards + scenario.home_reds),
        away_stats=replace(away, red_cards=away.red_cards + scenario.away_reds),
    )


def simulate(forecast: Forecast, state: MatchState, scenario: Scenario) -> dict[str, Any]:
    changed = apply_scenario(state, scenario)
    return {
        "clock_label": state.clock_label,
        "score": [changed.score_home, changed.score_away],
        "before": asdict(live_forecast(forecast, state)),
        "after": asdict(live_forecast(forecast, changed)),
    }
