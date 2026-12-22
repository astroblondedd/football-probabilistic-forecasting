"""Cache, rate limiter, providers and poller. No test touches the network."""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import httpx
import pytest

from app.api.domain import Forecast
from app.api.forecaster import ForecastUnavailable
from app.api.poller import ODDS, SCORES, Poller
from app.api.providers.api_football import ApiFootball, parse_fixture
from app.api.providers.base import Gateway, ProviderError
from app.api.providers.odds_api import OddsApi
from app.api.ratelimit import Policy, RateLimited, RateLimiter
from app.api.settings import Settings
from app.api.store import Store

KEY = "secret-key"
KICKOFF = datetime(2026, 12, 26, 15, 0, tzinfo=UTC)


class Clock:
    def __init__(self) -> None:
        self.time = KICKOFF.timestamp() - 3600

    def __call__(self) -> float:
        return self.time


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def store(tmp_path, clock) -> Store:
    return Store(tmp_path / "test.sqlite3", clock)


def fixture_json(status: str = "NS", elapsed: int | None = None, goals=(None, None), events=(), stats=()) -> dict:
    return {
        "fixture": {"id": 7, "date": KICKOFF.isoformat(), "status": {"short": status, "elapsed": elapsed, "extra": None}},
        "teams": {"home": {"id": 1, "name": "Manchester City"}, "away": {"id": 2, "name": "Hull City"}},
        "goals": {"home": goals[0], "away": goals[1]},
        "events": list(events),
        "statistics": list(stats),
    }  # fmt: skip


def event_json(team: int, kind: str, detail: str, minute: int, extra: int | None = None) -> dict:
    return {
        "time": {"elapsed": minute, "extra": extra}, "team": {"id": team}, "player": {"name": "A. Player"},
        "type": kind, "detail": detail,
    }  # fmt: skip


class FakeApis:
    """Stands in for both providers and records every request."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.status_code = 200
        self.fixture = fixture_json()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if "odds" in request.url.host:
            self.calls.append("odds")
            outcomes = [("Manchester City", 1.3), ("Draw", 5.5), ("Hull City", 10.0)]
            market = {"key": "h2h", "outcomes": [{"name": n, "price": p} for n, p in outcomes]}
            body = [{"home_team": "Manchester City", "away_team": "Hull City", "bookmakers": [{"markets": [market]}]}]
            return httpx.Response(self.status_code, json=body)
        self.calls.append("live" if "ids" in request.url.params else "fixtures")
        assert request.headers["x-apisports-key"] == KEY
        return httpx.Response(self.status_code, json={"errors": [], "response": [self.fixture]})


class FakeEngine:
    def forecast(self, home, away, kickoff) -> Forecast:
        if "Hull" not in (home, away):
            raise ForecastUnavailable("unknown")
        return Forecast(0.75, 0.15, 0.10, 2.4, 0.8)


def make_poller(store: Store, apis: FakeApis, daily: int = 95) -> Poller:
    limiter = RateLimiter(store, {SCORES: Policy(daily, 0), ODDS: Policy(16, 0)})
    client = httpx.AsyncClient(transport=httpx.MockTransport(apis))
    scores = ApiFootball(Gateway(SCORES, limiter, client), KEY)
    odds = OddsApi(Gateway(ODDS, limiter, client), KEY)
    return Poller(store, limiter, scores, odds, engine_factory=lambda now: FakeEngine())


def run_for(poller: Poller, clock: Clock, seconds: int, step: int = 5) -> None:
    async def loop() -> None:
        for _ in range(seconds // step):
            await poller.tick()
            clock.time += step

    asyncio.run(loop())


def test_cache_survives_restart_and_reports_age(store, clock):
    store.put("key", {"a": [1, 2]})
    clock.time += 42
    entry = Store(store.path, clock).get("key")
    assert entry.value == {"a": [1, 2]} and entry.age == pytest.approx(42)
    assert store.get("missing") is None


def test_daily_budget_is_enforced_and_survives_restart(store, clock):
    policies = {"p": Policy(3, 0)}
    limiter = RateLimiter(store, policies)
    for _ in range(3):
        limiter.acquire("p")
    restarted = RateLimiter(Store(store.path, clock), policies)
    assert restarted.remaining("p") == 0
    with pytest.raises(RateLimited, match="daily budget"):
        restarted.acquire("p")
    clock.time += 86_401
    restarted.acquire("p")


def test_minimum_interval_and_blocks(store, clock):
    limiter = RateLimiter(store, {"p": Policy(100, 10)})
    limiter.acquire("p")
    with pytest.raises(RateLimited, match="interval"):
        limiter.acquire("p")
    clock.time += 10
    limiter.block("p", 900, "HTTP 429")
    limiter.block("p", 60, "short")  # must not shorten the longer block
    clock.time += 120
    with pytest.raises(RateLimited, match="429"):
        limiter.acquire("p")


def test_concurrent_callers_cannot_overspend(store):
    limiter = RateLimiter(store, {"p": Policy(10, 0)})

    def attempt(_) -> bool:
        try:
            limiter.acquire("p")
        except RateLimited:
            return False
        return True

    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(attempt, range(40))) == 10


def test_poller_respects_every_cache_lifetime(store, clock):
    apis = FakeApis()
    poller = make_poller(store, apis)
    run_for(poller, clock, 3000)  # 60 to 10 minutes before kick-off
    assert apis.calls == ["fixtures", "odds"]
    clock.time = KICKOFF.timestamp()
    apis.calls.clear()
    apis.fixture = fixture_json("1H", 10, (0, 0))
    run_for(poller, clock, 600)
    # Never more than once a minute; slower when the daily budget would run out.
    assert 7 <= apis.calls.count("live") <= 10
    assert apis.calls.count("odds") == 1
    assert "fixtures" not in apis.calls


def test_polling_slows_down_when_budget_is_short(store, clock):
    poller = make_poller(store, FakeApis(), daily=11)
    assert poller.live_interval() == pytest.approx(7200 / 11)


def test_failure_keeps_old_data_and_backs_off(store, clock):
    apis = FakeApis()
    poller = make_poller(store, apis)
    run_for(poller, clock, 5)
    apis.status_code, apis.calls = 429, []
    clock.time += 7 * 3600
    run_for(poller, clock, 600)
    assert sorted(apis.calls) == ["fixtures", "odds"]  # one attempt each, then blocked for 15 minutes
    assert poller.matches()[0].home_team == "Man City"
    assert SCORES in poller.errors


def test_live_update_builds_timeline_and_market(store, clock):
    apis = FakeApis()
    poller = make_poller(store, apis)
    run_for(poller, clock, 5)
    clock.time = KICKOFF.timestamp() + 1200
    apis.fixture = fixture_json("1H", 20, (1, 0), [event_json(1, "Goal", "Normal Goal", 12)])
    run_for(poller, clock, 5)
    snapshot = poller.snapshot(poller.matches()[0])
    assert snapshot["match"]["score_home"] == 1
    assert snapshot["probabilities"]["home"] > 0.75
    assert [row["odds"] for row in snapshot["market"]["rows"]] == [1.3, 5.5, 10.0]
    assert [point["clock"] for point in poller.timeline("7")] == [20]


def test_errors_never_contain_the_key(store):
    def explode(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed for {request.url}")

    async def call() -> None:
        limiter = RateLimiter(store, {ODDS: Policy(5, 0)})
        client = httpx.AsyncClient(transport=httpx.MockTransport(explode))
        await OddsApi(Gateway(ODDS, limiter, client), KEY).odds()

    with pytest.raises(ProviderError) as caught:
        asyncio.run(call())
    assert KEY not in str(caught.value) and caught.value.__cause__ is None
    assert KEY not in repr(Settings(api_football_key=KEY, odds_api_key=KEY))


def test_api_football_reports_errors_sent_with_http_200(store):
    limiter = RateLimiter(store, {SCORES: Policy(5, 0)})
    body = {"errors": {"plan": "Free plans do not have access to this season"}, "response": []}
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body)))
    with pytest.raises(ProviderError, match="plan"):
        asyncio.run(ApiFootball(Gateway(SCORES, limiter, client), KEY).fixtures())


def test_parse_fixture_events_and_statistics():
    stats = [
        {"team": {"id": 1}, "statistics": [
            {"type": "Total Shots", "value": 9}, {"type": "expected_goals", "value": "1.35"},
            {"type": "Ball Possession", "value": "61%"}]},
    ]  # fmt: skip
    events = [
        event_json(2, "Goal", "Own Goal", 30),  # listed under the scorer's own team
        event_json(1, "Goal", "Missed Penalty", 40),
        event_json(2, "Card", "Yellow Card", 41),
        event_json(2, "Card", "Red Card", 45, 2),
        event_json(1, "subst", "Substitution 1", 60),
    ]
    match = parse_fixture(fixture_json("2H", 63, (1, 0), events, stats))
    assert (match.home_team, match.away_team, match.status, match.clock) == ("Man City", "Hull", "live", 63)
    assert [(e.kind, e.side, e.label) for e in match.events] == [
        ("own_goal", "home", "30'"), ("yellow", "away", "41'"), ("red", "away", "45+2'"),
    ]  # fmt: skip
    assert (match.home_stats.shots, match.home_stats.xg, match.home_stats.possession) == (9, 1.35, 61)
    assert match.away_stats.xg is None and match.away_stats.red_cards == 1


def test_stored_payload_is_plain_json(store, clock):
    poller = make_poller(store, FakeApis())
    run_for(poller, clock, 5)
    json.dumps(poller.snapshot(poller.matches()[0]))
