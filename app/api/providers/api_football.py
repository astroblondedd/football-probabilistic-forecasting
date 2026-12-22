"""API-Football v3: fixtures, live scores, events and statistics."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from app.api.domain import GOAL_KINDS, MatchEvent, MatchState, Side, Status, TeamStats
from app.api.providers.base import Gateway, ProviderError
from app.api.team_names import canonical

URL = "https://v3.football.api-sports.io/fixtures"
PREMIER_LEAGUE = "39"
MAX_IDS = 20  # one request returns up to 20 matches with events and statistics
STATUS: dict[str, Status] = {
    "TBD": "scheduled", "NS": "scheduled",
    "1H": "live", "2H": "live", "ET": "live", "BT": "live", "P": "live", "LIVE": "live", "INT": "live",
    "HT": "halftime",
    "FT": "finished", "AET": "finished", "PEN": "finished", "AWD": "finished", "WO": "finished",
}  # fmt: skip


class ApiFootball:
    def __init__(self, gateway: Gateway, key: str) -> None:
        self._gateway = gateway
        self._headers = {"x-apisports-key": key}

    async def fixtures(self) -> list[MatchState]:
        """Matches from yesterday to eight days ahead."""
        today = datetime.now(UTC).date()
        return await self._fetch(
            {
                "league": PREMIER_LEAGUE,
                "season": str(today.year if today.month >= 7 else today.year - 1),
                "from": str(today - timedelta(days=1)),
                "to": str(today + timedelta(days=8)),
            }
        )

    async def live(self, match_ids: list[str]) -> list[MatchState]:
        return await self._fetch({"ids": "-".join(match_ids[:MAX_IDS])})

    async def _fetch(self, params: dict[str, str]) -> list[MatchState]:
        payload = await self._gateway.get_json(URL, params, self._headers)
        if payload.get("errors"):  # plan and quota errors arrive with HTTP 200
            errors = payload["errors"]
            kinds = ", ".join(errors) if isinstance(errors, dict) else "request rejected"
            raise ProviderError(f"api_football: {kinds}")
        return [parse_fixture(item) for item in payload["response"]]


def parse_fixture(item: dict[str, Any]) -> MatchState:
    fixture, teams, goals = item["fixture"], item["teams"], item["goals"]
    home_id = teams["home"]["id"]
    score = goals["home"] or 0, goals["away"] or 0
    events = [parse_event(raw, home_id) for raw in item.get("events") or []]
    events = _fix_own_goal_sides([event for event in events if event], score)
    status = STATUS.get(fixture["status"]["short"], "postponed")
    elapsed, extra = fixture["status"].get("elapsed") or 0, fixture["status"].get("extra") or 0
    return MatchState(
        match_id=str(fixture["id"]),
        home_team=canonical(teams["home"]["name"]),
        away_team=canonical(teams["away"]["name"]),
        kickoff=fixture["date"],
        status=status,
        clock=elapsed + extra if elapsed >= 90 else elapsed,
        clock_label=_clock_label(status, elapsed, extra),
        score_home=score[0],
        score_away=score[1],
        home_stats=_stats(item, home_id, events, "home"),
        away_stats=_stats(item, teams["away"]["id"], events, "away"),
        events=tuple(sorted(events, key=lambda event: event.clock)),
    )


def parse_event(raw: dict[str, Any], home_id: int) -> MatchEvent | None:
    """Goals and cards only; substitutions, VAR checks and missed penalties are ignored."""
    detail = raw.get("detail") or ""
    if raw["type"] == "Goal" and detail != "Missed Penalty":
        kind = "own_goal" if detail == "Own Goal" else "goal"
    elif raw["type"] == "Card":
        kind = "yellow" if detail == "Yellow Card" else "red"
    else:
        return None
    elapsed, extra = raw["time"]["elapsed"], raw["time"].get("extra") or 0
    return MatchEvent(
        clock=elapsed + extra if elapsed >= 90 else elapsed,
        label=f"{elapsed}+{extra}'" if extra else f"{elapsed}'",
        kind=kind,
        side="home" if raw["team"]["id"] == home_id else "away",
        player=(raw.get("player") or {}).get("name"),
    )


def _fix_own_goal_sides(events: list[MatchEvent], score: tuple[int, int]) -> list[MatchEvent]:
    """If goals do not add up to the score, own goals were credited to the scorer's team."""
    tally = sum(event.side == "home" for event in events if event.kind in GOAL_KINDS)
    if tally == score[0]:
        return events
    other: dict[Side, Side] = {"home": "away", "away": "home"}
    return [
        MatchEvent(event.clock, event.label, event.kind, other[event.side], event.player)
        if event.kind == "own_goal"
        else event
        for event in events
    ]


def _stats(item: dict[str, Any], team_id: int, events: list[MatchEvent], side: Side) -> TeamStats:
    block = next((s for s in item.get("statistics") or [] if s["team"]["id"] == team_id), None)
    values = {entry["type"]: entry["value"] for entry in block["statistics"]} if block else {}
    cards = [event.kind for event in events if event.side == side]
    possession, xg = values.get("Ball Possession"), values.get("expected_goals")
    return TeamStats(
        shots=values.get("Total Shots"),
        shots_on_target=values.get("Shots on Goal"),
        xg=float(xg) if xg is not None else None,
        yellow_cards=cards.count("yellow"),
        red_cards=cards.count("red"),
        possession=int(str(possession).rstrip("%")) if possession else None,
        corners=values.get("Corner Kicks"),
    )


def _clock_label(status: Status, elapsed: int, extra: int) -> str:
    fixed = {"scheduled": "Not started", "halftime": "HT", "finished": "FT", "postponed": "Postponed"}
    return fixed.get(status) or (f"{elapsed}+{extra}'" if extra else f"{elapsed}'")
