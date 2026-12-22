"""HTTP and Server-Sent Events API. No route ever calls an external provider."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

import httpx
from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from app.api.database import Database
from app.api.domain import MatchState
from app.api.ledger import Ledger
from app.api.methodology import methodology
from app.api.poller import ODDS, SCORES, Poller, train_engine
from app.api.providers.api_football import ApiFootball
from app.api.providers.base import Gateway
from app.api.providers.odds_api import OddsApi
from app.api.ratelimit import Policy, RateLimiter
from app.api.replay import Replay, load_replays
from app.api.settings import Settings
from app.api.snapshot import timeline_point
from app.api.store import Store
from app.api.track_record import track_record
from app.api.whatif import Scenario, simulate

HEARTBEAT_SECONDS = 15.0
MAX_STREAMS = 200  # open connections; protects a small public server
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


class WhatIfRequest(BaseModel):
    mode: Literal["replay", "live"]
    match_id: str
    clock: int = 0  # replay only; live mode uses the current state
    scenario: Scenario


def build_poller(settings: Settings, database: Database, client: httpx.AsyncClient) -> Poller:
    store = Store(database)
    limiter = RateLimiter(
        store,
        {
            SCORES: Policy(settings.api_football_daily_limit, min_interval=7),
            ODDS: Policy(settings.odds_api_daily_limit, min_interval=60),
        },
    )
    scores = ApiFootball(Gateway(SCORES, limiter, client), settings.api_football_key) if settings.api_football_key else None
    odds = OddsApi(Gateway(ODDS, limiter, client), settings.odds_api_key) if settings.odds_api_key else None
    return Poller(store, limiter, scores, odds, train_engine if settings.train_in_web else None)


def create_app(settings: Settings | None = None, poller: Poller | None = None) -> FastAPI:
    """``poller`` can be injected by tests; it is then not started in the background."""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        database = poller.store.database if poller else Database(settings.database_url or settings.database)
        app.state.database = database
        app.state.ledger = Ledger(database)
        app.state.streams = 0
        async with httpx.AsyncClient() as client:
            app.state.poller = poller or build_poller(settings, database, client)
            task = None if poller else asyncio.create_task(app.state.poller.run())
            yield
            if task:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        database.close()

    app = FastAPI(title="EPL live match analysis", lifespan=lifespan)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "Last-Event-ID"],
        )
    _add_health_routes(app)
    _add_routes(app, settings)
    return app


def _add_health_routes(app: FastAPI) -> None:
    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        """Liveness for the host's frequent checks. Does not wake a sleeping database."""
        return {"status": "ok", "database": request.app.state.database.dialect}

    @app.get("/health/ready")
    def ready(request: Request) -> JSONResponse:
        healthy = request.app.state.database.is_healthy()
        return JSONResponse({"status": "ok" if healthy else "unavailable"}, 200 if healthy else 503)


def _add_routes(app: FastAPI, settings: Settings) -> None:
    @app.get("/api/status")
    def status(request: Request) -> dict[str, Any]:
        return {
            "live_enabled": settings.live_enabled,
            "odds_enabled": settings.odds_api_key is not None,
            **request.app.state.poller.status(),
        }

    @app.get("/api/matches")
    def matches(request: Request) -> dict[str, Any]:
        live = request.app.state.poller.matches()
        return {
            "replay": [replay.summary() for replay in load_replays().values()],
            "live": [_live_summary(match) for match in live],
        }

    @app.get("/api/replay/{match_id}/stream")
    async def replay_stream(
        request: Request,
        match_id: str,
        start: Annotated[int, Query(ge=0, le=130)] = 0,
        speed: Annotated[float, Query(gt=0, le=1000)] = 1.0,
        last_event_id: Annotated[str | None, Header()] = None,
    ) -> StreamingResponse:
        """``speed`` is match minutes per second. Reconnecting browsers resume where they were."""
        if last_event_id and last_event_id.isdigit():
            start = int(last_event_id)
        return _sse(request.app, replay_events(_find_replay(match_id), start, speed))

    @app.get("/api/live/{match_id}/stream")
    async def live_stream(request: Request, match_id: str) -> StreamingResponse:
        poller = request.app.state.poller
        _find_live(poller, match_id)
        return _sse(request.app, live_events(poller, match_id))

    @app.get("/api/track-record")
    def track_record_page(request: Request, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "public, max-age=60"
        return track_record(request.app.state.ledger.rows())

    @app.get("/api/methodology")
    def methodology_page() -> dict[str, Any]:
        return methodology()

    @app.post("/api/what-if")
    def what_if(request: Request, body: WhatIfRequest) -> dict[str, Any]:
        if body.mode == "replay":
            replay = _find_replay(body.match_id)
            state, forecast = replay.state_at(body.clock), replay.forecast
        else:
            poller = request.app.state.poller
            state = _find_live(poller, body.match_id)
            forecast, reason = poller.forecast(body.match_id)
            if forecast is None:
                raise HTTPException(409, reason)
        if state.status in ("finished", "postponed"):
            raise HTTPException(409, "The match is not in play.")
        return simulate(forecast, state, body.scenario)


async def replay_events(replay: Replay, start: int, speed: float) -> AsyncIterator[str]:
    """``init`` carries the history up to ``start``; each ``tick`` adds one minute."""
    start = min(start, replay.final_clock)
    timeline = await asyncio.to_thread(lambda: replay.timeline)
    first = {"snapshot": replay.snapshot(start), "timeline": timeline[: start + 1]}
    yield format_event("init", first, start)
    for clock in range(start + 1, replay.final_clock + 1):
        await asyncio.sleep(1 / speed)
        yield format_event("tick", {"snapshot": replay.snapshot(clock), "point": timeline[clock]}, clock)
    yield format_event("end", {})


async def live_events(poller: Poller, match_id: str) -> AsyncIterator[str]:
    """Push a snapshot whenever the poller stores something new."""
    seen = poller.version
    match = _find_live(poller, match_id)
    yield format_event("init", {"snapshot": poller.snapshot(match), "timeline": poller.timeline(match_id)})
    while True:
        version = await poller.wait_for_change(seen, HEARTBEAT_SECONDS)
        if version == seen:
            yield ": keep-alive\n\n"
            continue
        seen = version
        match = next((m for m in poller.matches() if m.match_id == match_id), None)
        if match is None:
            break
        forecast, _ = poller.forecast(match_id)
        point = timeline_point(forecast, match) if forecast and match.status != "scheduled" else None
        yield format_event("tick", {"snapshot": poller.snapshot(match), "point": point})
        if match.status == "finished":
            break
    yield format_event("end", {})


def format_event(name: str, data: dict[str, Any], event_id: int | None = None) -> str:
    identity = f"id: {event_id}\n" if event_id is not None else ""
    return f"event: {name}\n{identity}data: {json.dumps(data, separators=(',', ':'))}\n\n"


def _sse(app: FastAPI, events: AsyncIterator[str]) -> StreamingResponse:
    if app.state.streams >= MAX_STREAMS:
        raise HTTPException(503, "Too many viewers right now. Please try again shortly.")

    async def counted() -> AsyncIterator[str]:
        app.state.streams += 1
        try:
            async for event in events:
                yield event
        finally:
            app.state.streams -= 1

    return StreamingResponse(counted(), media_type="text/event-stream", headers=SSE_HEADERS)


def _find_replay(match_id: str) -> Replay:
    replay = load_replays().get(match_id)
    if replay is None:
        raise HTTPException(404, "Unknown replay")
    return replay


def _find_live(poller: Poller, match_id: str) -> MatchState:
    match = next((match for match in poller.matches() if match.match_id == match_id), None)
    if match is None:
        raise HTTPException(404, "Unknown match")
    return match


def _live_summary(match: MatchState) -> dict[str, Any]:
    return {
        "id": match.match_id, "home_team": match.home_team, "away_team": match.away_team,
        "kickoff": match.kickoff, "status": match.status, "clock_label": match.clock_label,
        "score": [match.score_home, match.score_away],
    }  # fmt: skip


app = create_app()
