"""Short, rule-based match analysis. Every sentence is derived from the numbers shown."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from app.api.domain import GOAL_KINDS, MatchEvent, MatchState

XG_GAP = 0.6
PRESSURE_WINDOW = 15
PRESSURE_SHOTS = 4
MARKET_GAP = 0.05


@dataclass(frozen=True)
class Insight:
    kind: str
    title: str
    body: str


def analyse(state: MatchState, timeline: list[dict[str, Any]], market: dict[str, Any] | None) -> list[Insight]:
    """Most important points first."""
    if not timeline:
        return []
    found = [
        _headline(state, timeline),
        _turning_point(state, timeline),
        _red_cards(state),
        _chances_against_score(state),
        _pressure(state),
        _market_gap(state, market),
    ]
    return [insight for insight in found if insight]


def _names(state: MatchState) -> dict[str, str]:
    return {"home": state.home_team, "away": state.away_team, "draw": "The draw"}


def _headline(state: MatchState, timeline: list[dict[str, Any]]) -> Insight:
    first, now = timeline[0], timeline[-1]
    score = f"{state.home_team} {state.score_home}-{state.score_away} {state.away_team}"
    if state.status == "finished":
        result = max(("home", "draw", "away"), key=lambda name: now[name])
        return Insight("result", f"Full time: {score}", f"This result was {first[result]:.0%} likely before kick-off.")
    leader = max(("home", "draw", "away"), key=lambda name: now[name])
    body = f"{now[leader]:.0%} now, {first[leader]:.0%} before kick-off."
    return Insight("state", f"{_names(state)[leader]} most likely", body)


def _event_phrase(event: MatchEvent) -> str:
    what = {"red": "red card", "own_goal": "own goal"}.get(event.kind, "goal")
    return f"{event.player}'s {what} at {event.label}" if event.player else f"a {what} at {event.label}"


def _turning_point(state: MatchState, timeline: list[dict[str, Any]]) -> Insight | None:
    """Goals or red cards behind the largest shift in either team's win probability.

    Events that fall between the same two timeline points share one shift, so all are named.
    """
    decisive = [event for event in state.events if event.kind in (*GOAL_KINDS, "red")]
    best: tuple[float, str, str] | None = None
    for before, after in pairwise(timeline):
        causes = [event for event in decisive if before["clock"] < event.clock <= after["clock"]]
        if not causes:
            continue
        side = max(("home", "away"), key=lambda name: abs(after[name] - before[name]))
        shift = after[side] - before[side]
        if best is None or abs(shift) > abs(best[0]):
            best = (shift, side, " and ".join(_event_phrase(event) for event in causes))
    if best is None:
        return None
    shift, side, what = best
    what = what[0].upper() + what[1:]
    direction = "raised" if shift > 0 else "cut"
    body = f"{what} {direction} {_names(state)[side]}'s win chance by {abs(shift) * 100:.0f} points."
    return Insight("turning_point", "Biggest swing", body)


def _red_cards(state: MatchState) -> Insight | None:
    home, away = state.home_stats.red_cards, state.away_stats.red_cards
    if home == away or state.status == "finished":
        return None
    short = state.home_team if home > away else state.away_team
    return Insight("red_card", f"{short} are a player down", f"{11 - home} against {11 - away} on the pitch.")


def _chances_against_score(state: MatchState) -> Insight | None:
    home, away = state.home_stats.xg, state.away_stats.xg
    if home is None or away is None or abs(home - away) < XG_GAP:
        return None
    better, lead = (state.home_team, state.score_home - state.score_away) if home > away else (
        state.away_team, state.score_away - state.score_home)  # fmt: skip
    title = f"{better} are creating more" if state.status != "finished" else f"{better} created more"
    verdict = "The score reflects it." if lead > 0 else "The score does not reflect it."
    return Insight("chances", title, f"Expected goals {home:.1f} to {away:.1f}. {verdict}")


def _pressure(state: MatchState) -> Insight | None:
    if state.status != "live":
        return None
    recent = [e.side for e in state.events if e.clock > state.clock - PRESSURE_WINDOW and _is_attempt(e.kind)]
    home, away = recent.count("home"), recent.count("away")
    if abs(home - away) < PRESSURE_SHOTS:
        return None
    team = state.home_team if home > away else state.away_team
    body = f"{max(home, away)} shots to {min(home, away)} in the last {PRESSURE_WINDOW} minutes."
    return Insight("pressure", f"{team} are applying pressure", body)


def _is_attempt(kind: str) -> bool:
    return kind in ("shot", "goal")


def _market_gap(state: MatchState, market: dict[str, Any] | None) -> Insight | None:
    if not market:
        return None
    row = max(market["rows"], key=lambda item: abs(item["edge"]))
    if abs(row["edge"]) < MARKET_GAP:
        return None
    direction = "higher" if row["edge"] > 0 else "lower"
    name = _names(state)[row["outcome"]]
    body = f"The model is {abs(row['edge']) * 100:.0f} points {direction} than the market on {name.lower() if name == 'The draw' else name}."
    return Insight("market", "Model and market disagree", body)
