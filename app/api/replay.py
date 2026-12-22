"""Replay Mode: bundled historical matches streamed minute by minute."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any

from app.api.domain import (
    GOAL_KINDS,
    Forecast,
    MarketOdds,
    MatchEvent,
    MatchState,
    Side,
    TeamStats,
    forecast_from_dict,
)
from app.api.inplay import simulated_market
from app.api.snapshot import build_snapshot, timeline_point

REPLAY_DIR = Path(__file__).parent / "replay_data"
MIN_FINAL_CLOCK = 94


@dataclass(frozen=True)
class Replay:
    id: str
    headline: str
    season: int
    home_team: str
    away_team: str
    kickoff: str
    forecast: Forecast
    closing_odds: MarketOdds
    events: tuple[MatchEvent, ...]

    @classmethod
    def load(cls, path: Path) -> Replay:
        data = json.loads(path.read_text("utf-8"))
        converted = {
            "forecast": forecast_from_dict(data["forecast"]),
            "closing_odds": MarketOdds(**data["closing_odds"]),
            "events": tuple(MatchEvent(**event) for event in data["events"]),
        }
        return cls(**data | converted)

    @property
    def final_clock(self) -> int:
        """Clock value of the final whistle."""
        return max(MIN_FINAL_CLOCK, max(event.clock for event in self.events) + 1)

    def state_at(self, clock: int) -> MatchState:
        """The match as it stood at ``clock``. Later events are never included."""
        clock = max(0, min(clock, self.final_clock))
        finished = clock == self.final_clock
        events = tuple(event for event in self.events if event.clock <= clock)
        label = "FT" if finished else f"90+{clock - 90}'" if clock > 90 else f"{clock}'"
        return MatchState(
            match_id=self.id,
            home_team=self.home_team,
            away_team=self.away_team,
            kickoff=self.kickoff,
            status="finished" if finished else "live" if clock else "scheduled",
            clock=clock,
            clock_label=label if clock else "Kick-off",
            score_home=sum(e.kind in GOAL_KINDS and e.side == "home" for e in events),
            score_away=sum(e.kind in GOAL_KINDS and e.side == "away" for e in events),
            home_stats=_team_stats(events, "home"),
            away_stats=_team_stats(events, "away"),
            events=events,
        )

    @cached_property
    def timeline(self) -> list[dict[str, Any]]:
        return [timeline_point(self.forecast, self.state_at(c)) for c in range(self.final_clock + 1)]

    def snapshot(self, clock: int) -> dict[str, Any]:
        state = self.state_at(clock)
        odds = simulated_market(self.closing_odds, state) if state.clock else self.closing_odds
        return build_snapshot(state, self.forecast, odds, self.timeline[: state.clock + 1])

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id, "headline": self.headline, "season": self.season, "kickoff": self.kickoff,
            "home_team": self.home_team, "away_team": self.away_team, "final_clock": self.final_clock,
        }  # fmt: skip


def _team_stats(events: tuple[MatchEvent, ...], side: Side) -> TeamStats:
    own = [event for event in events if event.side == side]
    attempts = [event for event in own if event.kind in ("shot", "goal")]
    return TeamStats(
        shots=len(attempts),
        shots_on_target=sum(event.on_target for event in attempts),
        xg=round(sum(event.xg or 0.0 for event in attempts), 3),
        yellow_cards=sum(event.kind == "yellow" for event in own),
        red_cards=sum(event.kind == "red" for event in own),
    )


@lru_cache
def load_replays() -> dict[str, Replay]:
    replays = [Replay.load(path) for path in REPLAY_DIR.glob("*.json")]
    return {replay.id: replay for replay in sorted(replays, key=lambda r: r.kickoff, reverse=True)}
