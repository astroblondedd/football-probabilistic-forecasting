"""Forecasts written by the scheduled jobs and read by the web server.

The web server then needs neither the model libraries nor time to train after waking up.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from app.api.domain import Forecast, MatchState
from app.api.ledger import match_key
from app.api.store import Store

KEY = "published_forecasts"
KEEP_SECONDS = 2 * 86_400.0


def season_of(kickoff: datetime) -> int:
    return kickoff.year if kickoff.month >= 7 else kickoff.year - 1


def published_entry(home: str, away: str, kickoff: datetime, forecast: Forecast, locked: bool) -> dict[str, Any]:
    return {
        "home_team": home, "away_team": away, "kickoff": kickoff.astimezone(UTC).isoformat(),
        "forecast": asdict(forecast), "locked": locked,
    }  # fmt: skip


def publish(store: Store, entries: list[dict[str, Any]]) -> int:
    """Add or update entries. A locked forecast is never replaced by an unlocked one."""
    current = read_published(store)
    for entry in entries:
        key = match_key(season_of(datetime.fromisoformat(entry["kickoff"])), entry["home_team"], entry["away_team"])
        if entry["locked"] or not current.get(key, {}).get("locked"):
            current[key] = entry
    cutoff = store.now() - KEEP_SECONDS
    kept = {k: e for k, e in current.items() if datetime.fromisoformat(e["kickoff"]).timestamp() > cutoff}
    store.put(KEY, kept)
    return len(kept)


def read_published(store: Store) -> dict[str, dict[str, Any]]:
    entry = store.get(KEY)
    return dict(entry.value) if entry else {}


def upcoming_states(store: Store) -> list[MatchState]:
    """Fixture list for a site without a live-score key: published matches yet to kick off."""
    return [
        MatchState(
            match_id=key, home_team=entry["home_team"], away_team=entry["away_team"], kickoff=entry["kickoff"],
            status="scheduled", clock=0, clock_label="Kick-off", score_home=0, score_away=0,
        )
        for key, entry in read_published(store).items()
        if datetime.fromisoformat(entry["kickoff"]).timestamp() > store.now()
    ]  # fmt: skip
