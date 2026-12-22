"""Provider-neutral match types shared by replay and live mode."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Side = Literal["home", "away"]
EventKind = Literal["goal", "own_goal", "red", "yellow", "shot"]
Status = Literal["scheduled", "live", "halftime", "finished", "postponed"]
GOAL_KINDS = ("goal", "own_goal")


@dataclass(frozen=True)
class MatchEvent:
    """``side`` is the team that benefits from a goal, or the team that is carded."""

    clock: int
    label: str
    kind: EventKind
    side: Side
    player: str | None = None
    xg: float | None = None
    on_target: bool = False
    time_estimated: bool = False


@dataclass(frozen=True)
class TeamStats:
    """None means the feed does not provide the number."""

    shots: int | None = None
    shots_on_target: int | None = None
    xg: float | None = None
    yellow_cards: int = 0
    red_cards: int = 0
    possession: int | None = None
    corners: int | None = None


@dataclass(frozen=True)
class MatchState:
    match_id: str
    home_team: str
    away_team: str
    kickoff: str
    status: Status
    clock: int
    clock_label: str
    score_home: int
    score_away: int
    home_stats: TeamStats = field(default_factory=TeamStats)
    away_stats: TeamStats = field(default_factory=TeamStats)
    events: tuple[MatchEvent, ...] = ()


@dataclass(frozen=True)
class Driver:
    """Contribution to home-versus-away log-odds. Positive favours the home team."""

    name: str
    value: float


@dataclass(frozen=True)
class Forecast:
    """Pre-match forecast from the existing engine."""

    home: float
    draw: float
    away: float
    home_rate: float
    away_rate: float
    drivers: tuple[Driver, ...] = ()
    source: str = ""
    notes: tuple[str, ...] = ()
    model_version: str = ""


@dataclass(frozen=True)
class MarketOdds:
    """Decimal 1X2 prices, margin included."""

    home: float
    draw: float
    away: float
    source: str


def state_from_dict(data: dict) -> MatchState:
    """Rebuild a state that was stored as JSON."""
    return MatchState(
        **data
        | {
            "home_stats": TeamStats(**data["home_stats"]),
            "away_stats": TeamStats(**data["away_stats"]),
            "events": tuple(MatchEvent(**event) for event in data["events"]),
        }
    )


def forecast_from_dict(data: dict) -> Forecast:
    return Forecast(
        **data
        | {
            "drivers": tuple(Driver(**driver) for driver in data["drivers"]),
            "notes": tuple(data["notes"]),
        }
    )
