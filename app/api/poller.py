"""Background service: the only code that talks to external providers.

User requests read what this service has already stored. Each refresh is skipped while the
cached copy is young enough, and every request still has to pass the rate limiter.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pandas as pd

from app.api.domain import Forecast, MarketOdds, MatchState, forecast_from_dict, state_from_dict
from app.api.errors import ForecastUnavailable
from app.api.ledger import match_key
from app.api.providers.base import OddsProvider, ProviderError, ScoresProvider
from app.api.published import read_published, season_of, upcoming_states
from app.api.ratelimit import RateLimited, RateLimiter
from app.api.settings import FIXTURES_TTL, LIVE_TTL, ODDS_IDLE_TTL, ODDS_LIVE_TTL
from app.api.snapshot import build_snapshot, timeline_point
from app.api.store import Store
from src.data.fetch import SourceUnavailable

if TYPE_CHECKING:
    from app.api.forecaster import ForecastEngine

LOGGER = logging.getLogger(__name__)
TICK_SECONDS = 5
SCORES, ODDS = "api_football", "odds_api"
LIVE_BEFORE, LIVE_AFTER = 5 * 60, 3 * 3600  # seconds around kick-off in which to poll
TYPICAL_MATCH_SECONDS = 2 * 3600
RETRY_SECONDS = 30  # after a local rate-limit refusal; spares the database a check every tick
EngineFactory = Callable[[pd.Timestamp], "ForecastEngine"]


def train_engine(now: pd.Timestamp) -> ForecastEngine:
    """Imported on demand: the model libraries are heavy and a small web host never needs them."""
    from app.api.forecaster import ForecastEngine

    return ForecastEngine.train(now)


class Poller:
    def __init__(
        self,
        store: Store,
        limiter: RateLimiter,
        scores: ScoresProvider | None,
        odds: OddsProvider | None,
        engine_factory: EngineFactory | None = train_engine,
    ) -> None:
        self.store = store
        self.limiter = limiter
        self.scores = scores
        self.odds = odds
        self.engine_factory = engine_factory
        self.errors: dict[str, str] = {}
        self.version = 0
        self._retry_at: dict[str, float] = {}
        self._changed = asyncio.Condition()

    async def run(self) -> None:
        """Poll until cancelled. One bad cycle never stops the service."""
        while True:
            try:
                await self.tick()
            except Exception as error:
                LOGGER.exception("Polling cycle failed")
                self.errors["poller"] = type(error).__name__
            await asyncio.sleep(TICK_SECONDS)

    async def tick(self) -> None:
        """Refresh whatever has expired."""
        if self.scores is None:
            return
        changed = await self._refresh("fixtures", FIXTURES_TTL, SCORES, self._fetch_fixtures)
        if changed:
            await self._forecast_fixtures()
        active = self.active_match_ids()
        if active:
            changed |= await self._refresh("live", self.live_interval(), SCORES, lambda: self._fetch_live(active))
        if self.odds is not None:
            ttl = ODDS_LIVE_TTL if active else ODDS_IDLE_TTL
            changed |= await self._refresh("odds", ttl, ODDS, self._fetch_odds)
        if changed:
            await self._announce()

    def live_interval(self) -> float:
        """60 seconds, stretched when the remaining budget would not last a match."""
        return max(LIVE_TTL, TYPICAL_MATCH_SECONDS / max(1, self.limiter.remaining(SCORES)))

    def active_match_ids(self) -> list[str]:
        now = self.store.now()
        return [
            match.match_id
            for match in self.matches()
            if match.status not in ("finished", "postponed")
            and -LIVE_BEFORE <= now - datetime.fromisoformat(match.kickoff).timestamp() <= LIVE_AFTER
        ]

    async def _refresh(self, key: str, ttl: float, provider: str, fetch: Callable[[], Awaitable[Any]]) -> bool:
        """Fetch and store when stale. On failure keep the old copy and record why."""
        entry = self.store.get(key)
        if (entry and entry.age < ttl) or self.store.now() < self._retry_at.get(key, 0.0):
            return False
        try:
            self.store.put(key, await fetch())
        except RateLimited as error:
            self.errors[provider] = str(error)
            self._retry_at[key] = self.store.now() + RETRY_SECONDS
            return False
        except ProviderError as error:
            LOGGER.warning("%s", error)
            self.errors[provider] = str(error)
            self.limiter.block(provider, LIVE_TTL, "retry delay after an error")
            return False
        self.errors.pop(provider, None)
        return True

    async def _fetch_fixtures(self) -> list[dict]:
        return [asdict(match) for match in await self.scores.fixtures()]

    async def _fetch_live(self, match_ids: list[str]) -> list[dict]:
        """Store the latest states and extend each match's probability timeline."""
        latest = await self.scores.live(match_ids)
        previous = self.store.get("live")
        merged = {match["match_id"]: match for match in (previous.value if previous else [])}
        for match in latest:
            merged[match.match_id] = asdict(match)
            self._extend_timeline(match)
        known = {match.match_id for match in self.fixtures()}
        return [match for match_id, match in merged.items() if match_id in known]

    async def _fetch_odds(self) -> list[dict]:
        quotes = await self.odds.odds()
        fixtures = {(match.home_team, match.away_team) for match in self.fixtures()}
        teams = {team for pair in fixtures for team in pair}
        unknown = sorted({t for q in quotes for t in (q.home_team, q.away_team)} - teams)
        self.store.put("odds_unmatched", unknown)
        return [asdict(quote) for quote in quotes]

    async def _forecast_fixtures(self) -> None:
        """Train once per fixture refresh and price every match, off the event loop."""
        if self.engine_factory is None:
            return  # the scheduled jobs publish forecasts instead
        try:
            forecasts = await asyncio.to_thread(self._price, self.fixtures())
        except (ForecastUnavailable, SourceUnavailable) as error:
            self.errors["forecast"] = str(error)
            return
        self.errors.pop("forecast", None)
        self.store.put("forecasts", forecasts)

    def _price(self, matches: list[MatchState]) -> dict[str, dict]:
        """A match keeps the forecast it had before kick-off."""
        engine = self.engine_factory(pd.Timestamp.now(tz="UTC"))
        entry = self.store.get("forecasts")
        saved = entry.value if entry else {}
        priced = {}
        for match in matches:
            if match.status != "scheduled" and "error" not in saved.get(match.match_id, {"error": ""}):
                priced[match.match_id] = saved[match.match_id]
                continue
            try:
                kickoff = pd.Timestamp(match.kickoff).tz_convert("UTC")
                priced[match.match_id] = asdict(engine.forecast(match.home_team, match.away_team, kickoff))
            except ForecastUnavailable as error:
                priced[match.match_id] = {"error": str(error)}
        return priced

    def _extend_timeline(self, match: MatchState) -> None:
        forecast, _ = self.forecast(match.match_id)
        if forecast is None or match.status in ("scheduled", "postponed"):
            return
        earlier = [point for point in self.timeline(match.match_id) if point["clock"] < match.clock]
        self.store.put(f"timeline:{match.match_id}", [*earlier, timeline_point(forecast, match)])

    # Everything below only reads the store and is safe to call from user requests.

    def fixtures(self) -> list[MatchState]:
        entry = self.store.get("fixtures")
        return [state_from_dict(match) for match in entry.value] if entry else []

    def matches(self) -> list[MatchState]:
        """Fixtures overlaid with live states, unless the fixture list is newer."""
        fixtures, live = self.store.get("fixtures"), self.store.get("live")
        if fixtures is None:
            return sorted(upcoming_states(self.store), key=lambda match: match.kickoff)
        states = {match["match_id"]: match for match in fixtures.value}
        if live:
            for match in live.value:
                known = states.get(match["match_id"])
                if known and (live.age <= fixtures.age or known["clock"] <= match["clock"]):
                    states[match["match_id"]] = match
        return sorted((state_from_dict(match) for match in states.values()), key=lambda match: match.kickoff)

    def timeline(self, match_id: str) -> list[dict[str, Any]]:
        entry = self.store.get(f"timeline:{match_id}")
        return entry.value if entry else []

    def forecast(self, match_id: str) -> tuple[Forecast | None, str | None]:
        """The forecast, or None with the reason it is missing."""
        entry = self.store.get("forecasts")
        saved = self._published_forecast(match_id) or (entry.value.get(match_id) if entry else None)
        if saved is None:
            return None, self.errors.get("forecast", "The forecast is not ready yet.")
        return (None, saved["error"]) if "error" in saved else (forecast_from_dict(saved), None)

    def _published_forecast(self, match_id: str) -> dict[str, Any] | None:
        """Forecast from the scheduled jobs. Matched by clubs, since providers use their own ids."""
        published = read_published(self.store)
        if not published:
            return None
        match = next((match for match in self.matches() if match.match_id == match_id), None)
        if match is None:
            return None
        key = match_key(season_of(datetime.fromisoformat(match.kickoff)), match.home_team, match.away_team)
        return published.get(key, {}).get("forecast")

    def market(self, match: MatchState) -> MarketOdds | None:
        entry = self.store.get("odds")
        for quote in entry.value if entry else []:
            if (quote["home_team"], quote["away_team"]) == (match.home_team, match.away_team):
                return MarketOdds(**quote["odds"])
        return None

    def snapshot(self, match: MatchState) -> dict[str, Any]:
        forecast, reason = self.forecast(match.match_id)
        timeline = self.timeline(match.match_id)
        if forecast and not timeline:
            timeline = [timeline_point(forecast, match)]
        return build_snapshot(match, forecast, self.market(match), timeline, (reason,) if reason else ())

    def status(self) -> dict[str, Any]:
        ages = {key: self.store.get(key) for key in ("fixtures", "live", "odds")}
        unmatched = self.store.get("odds_unmatched")
        return {
            "errors": dict(self.errors),
            "cache_age_seconds": {key: round(entry.age) for key, entry in ages.items() if entry},
            "requests_left": {name: self.limiter.remaining(name) for name in self.limiter.policies},
            "odds_teams_not_in_fixtures": unmatched.value if unmatched else [],
        }

    async def _announce(self) -> None:
        async with self._changed:
            self.version += 1
            self._changed.notify_all()

    async def wait_for_change(self, seen: int, timeout: float) -> int:
        """Return the new version, or ``seen`` if nothing changed in time."""
        async with self._changed:
            try:
                await asyncio.wait_for(self._changed.wait_for(lambda: self.version != seen), timeout)
            except TimeoutError:
                pass
            return self.version
