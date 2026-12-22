"""Assemble the JSON the dashboard receives on every update."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from app.api.analysis import analyse
from app.api.domain import GOAL_KINDS, Forecast, MarketOdds, MatchState
from app.api.inplay import OUTCOMES, fair_probabilities, live_forecast

MARKER_KINDS = (*GOAL_KINDS, "red", "yellow")


def timeline_point(forecast: Forecast, state: MatchState) -> dict[str, Any]:
    """One point of the win-probability chart, with the events that happened then."""
    probabilities = live_forecast(forecast, state)
    markers = [asdict(e) for e in state.events if e.clock == state.clock and e.kind in MARKER_KINDS]
    return {
        "clock": state.clock, "label": state.clock_label, "score": [state.score_home, state.score_away],
        **asdict(probabilities), "markers": markers,
    }  # fmt: skip


def market_panel(forecast: Forecast, state: MatchState, odds: MarketOdds | None) -> dict[str, Any] | None:
    """Model against market per outcome. ``edge`` is model minus market probability."""
    if odds is None or state.status in ("finished", "postponed"):
        return None
    probabilities = live_forecast(forecast, state)
    prices = [odds.home, odds.draw, odds.away]
    fair = fair_probabilities(odds)
    reference = fair or [1 / price for price in prices]
    rows = [
        {
            "outcome": name, "odds": price, "market": market,
            "model": getattr(probabilities, name), "edge": getattr(probabilities, name) - market,
        }
        for name, price, market in zip(OUTCOMES, prices, reference, strict=True)
    ]  # fmt: skip
    return {
        "source": odds.source,
        "margin": sum(1 / price for price in prices) - 1,
        "margin_removed": fair is not None,
        "rows": rows,
    }


def build_snapshot(
    state: MatchState,
    forecast: Forecast | None,
    odds: MarketOdds | None,
    timeline: list[dict[str, Any]],
    notes: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Full dashboard payload. Without a forecast, scores and stats still work."""
    match = asdict(state)
    match["events"] = [asdict(e) for e in state.events if e.kind in MARKER_KINDS]
    if forecast is None:
        return {
            "match": match, "probabilities": None, "market": None, "pre_match": None,
            "analysis": [], "notes": list(notes),
        }  # fmt: skip
    market = market_panel(forecast, state, odds)
    return {
        "match": match,
        "probabilities": asdict(live_forecast(forecast, state)),
        "market": market,
        "pre_match": asdict(forecast),
        "analysis": [asdict(insight) for insight in analyse(state, timeline, market)],
        "notes": [*notes, *forecast.notes],
    }
