"""Ledger locking and grading, scheduled jobs and the public endpoints.

Database tests run on SQLite, and also on Postgres when TEST_DATABASE_URL is set.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app import jobs
from app.api import forecaster, track_record
from app.api.database import Database
from app.api.domain import Forecast
from app.api.ledger import FinalResult, Ledger, Prediction, TooLate
from app.api.main import create_app
from app.api.published import publish, published_entry, read_published
from app.api.ratelimit import Policy, RateLimited, RateLimiter
from app.api.settings import Settings
from app.api.store import Store
from src.config import MODEL_VERSION

NOW = pd.Timestamp("2026-12-26 14:20", tz="UTC")
KICKOFF = pd.Timestamp("2026-12-26 15:00", tz="UTC")
PREDICTION = Prediction(2026, "Ipswich", "Brentford", KICKOFF.timestamp(), 0.2, 0.25, 0.55, "test", MODEL_VERSION)
RESULT = FinalResult(PREDICTION.match_key, KICKOFF.timestamp(), 1, 2, 4.0, 3.6, 1.9, "bet365")
FORECAST = Forecast(0.2, 0.25, 0.55, 0.9, 1.7, source="test", model_version=MODEL_VERSION)
TABLES = ("predictions_ledger", "cache", "requests", "blocks")


class Clock:
    def __init__(self, moment: pd.Timestamp = NOW) -> None:
        self.time = moment.timestamp()

    def __call__(self) -> float:
        return self.time


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        database = Database(tmp_path / "ledger.sqlite3")
    elif url := os.environ.get("TEST_DATABASE_URL"):
        database = Database(url)
        with database.transaction() as connection:
            for table in TABLES:
                connection.execute(text(f"DROP TABLE IF EXISTS {table}"))
    else:
        pytest.skip("TEST_DATABASE_URL is not set")
    yield database
    database.close()


@pytest.fixture
def clock() -> Clock:
    return Clock()


def test_first_lock_stands_and_is_never_overwritten(database, clock):
    ledger = Ledger(database, clock)
    assert ledger.lock(PREDICTION)
    assert not ledger.lock(replace(PREDICTION, p_home=0.5, p_away=0.25))
    (row,) = Ledger(database, clock).rows()
    assert (row["p_home"], row["p_away"]) == (0.2, 0.55)
    assert row["locked_at"] == pytest.approx(NOW.timestamp(), abs=1e-3) and row["graded_at"] is None


def test_nothing_can_be_locked_from_kickoff_onwards(database, clock):
    ledger = Ledger(database, clock)
    clock.time = KICKOFF.timestamp()
    with pytest.raises(TooLate):
        ledger.lock(PREDICTION)
    assert ledger.rows() == []


def test_database_itself_rejects_hindsight(database, clock):
    Ledger(database, clock).lock(PREDICTION)
    with pytest.raises(IntegrityError), database.transaction() as connection:
        connection.execute(text("UPDATE predictions_ledger SET locked_at = kickoff + 1"))


def test_grading_happens_once_and_keeps_the_forecast(database, clock):
    ledger = Ledger(database, clock)
    ledger.lock(PREDICTION)
    assert ledger.grade(RESULT)
    assert not ledger.grade(replace(RESULT, home_goals=5))
    (row,) = ledger.rows()
    assert (row["home_goals"], row["away_goals"], row["close_away"], row["p_home"]) == (1, 2, 1.9, 0.2)
    assert ledger.ungraded() == []


def test_match_played_before_its_lock_time_is_not_graded(database, clock):
    """If the kickoff moved forward, the lock may be too late to count."""
    ledger = Ledger(database, clock)
    ledger.lock(PREDICTION)
    assert not ledger.grade(replace(RESULT, kickoff=NOW.timestamp() - 60))


def test_simultaneous_locks_store_one_row(database, clock):
    ledger = Ledger(database, clock)
    with ThreadPoolExecutor(4) as pool:
        assert sum(pool.map(lambda _: ledger.lock(PREDICTION), range(12))) == 1


def test_cache_and_budget_work_on_both_databases(database, clock):
    store = Store(database, clock)
    store.put("key", [1])
    store.put("key", [2])
    clock.time += 30
    assert store.get("key").value == [2] and store.get("key").age == pytest.approx(30, abs=1e-3)
    limiter = RateLimiter(store, {"p": Policy(5, 0)})

    def attempt(_) -> bool:
        try:
            limiter.acquire("p")
        except RateLimited:
            return False
        return True

    with ThreadPoolExecutor(4) as pool:
        assert sum(pool.map(attempt, range(12))) == 5
    limiter.block("p", 900, "HTTP 429")
    limiter.block("p", 60, "short")
    clock.time += 120
    with pytest.raises(RateLimited, match="429"):
        limiter.acquire("p")


# Jobs


@pytest.fixture
def season(monkeypatch):
    """Two fixtures: one starts within the lock window, one a day later."""
    schedule = pd.DataFrame(
        {
            "season": 2026, "home_team": ["Ipswich", "Hull"], "away_team": ["Brentford", "Leeds"],
            "xg_kickoff": [KICKOFF.tz_localize(None), KICKOFF.tz_localize(None) + pd.Timedelta(days=1)],
        }
    )  # fmt: skip
    results = pd.DataFrame(
        {
            "season": [2026], "kickoff": [KICKOFF], "home_team": ["Ipswich"], "away_team": ["Brentford"],
            "home_goals": [1.0], "away_goals": [2.0], "result": ["A"],
            "pinnacle_home": [np.nan], "pinnacle_draw": [np.nan], "pinnacle_away": [np.nan],
            "bet365_home": [4.0], "bet365_draw": [3.6], "bet365_away": [1.9],
        }
    )  # fmt: skip
    trained = []
    engine = SimpleNamespace(forecast=lambda home, away, kickoff: FORECAST)
    monkeypatch.setattr(jobs, "load_schedule", lambda season: schedule)
    monkeypatch.setattr(jobs, "load_results", lambda season: (results, "test"))
    monkeypatch.setattr(forecaster.ForecastEngine, "train", lambda now: trained.append(now) or engine)
    return trained


def test_lock_then_grade_job(database, clock, season):
    store, ledger = Store(database, clock), Ledger(database, clock)
    assert jobs.lock(store, ledger, NOW) == 1
    assert [row["home_team"] for row in ledger.rows()] == ["Ipswich"]
    assert read_published(store)[PREDICTION.match_key]["locked"]
    assert jobs.lock(store, ledger, NOW) == 0  # a second run changes nothing and does not train
    assert len(season) == 1
    clock.time = KICKOFF.timestamp() + 86_400
    assert jobs.grade(ledger, KICKOFF + pd.Timedelta(days=1)) == 1
    (row,) = ledger.rows()
    assert (row["home_goals"], row["away_goals"], row["close_source"]) == (1, 2, "bet365")
    assert row["model_version"] == "v2.0-dc-lgbm-elo"


def test_ledger_from_the_first_version_is_upgraded_in_place(database, clock):
    """Rows locked before the column existed keep their forecast and get the old version."""
    Ledger(database, clock).lock(PREDICTION)
    with database.transaction() as connection:
        connection.execute(text("ALTER TABLE predictions_ledger DROP COLUMN model_version"))
    upgraded = Ledger(database, clock)
    Ledger(database, clock)  # opening it again changes nothing
    upgraded.lock(replace(PREDICTION, home_team="Hull"))
    versions = {row["home_team"]: row["model_version"] for row in upgraded.rows()}
    assert versions == {"Ipswich": "v1.0-lgbm-elo", "Hull": MODEL_VERSION}
    assert upgraded.rows()[0]["p_away"] == 0.55


def test_lock_job_skips_training_when_no_match_is_near(database, clock, season):
    assert jobs.lock(Store(database, clock), Ledger(database, clock), NOW - pd.Timedelta(hours=3)) == 0
    assert season == []


def test_weekly_refresh_cannot_replace_a_locked_forecast(database, clock):
    store = Store(database, clock)
    kickoff = KICKOFF.to_pydatetime()
    publish(store, [published_entry("Ipswich", "Brentford", kickoff, FORECAST, locked=True)])
    publish(store, [published_entry("Ipswich", "Brentford", kickoff, replace(FORECAST, home=0.9), locked=False)])
    assert read_published(store)[PREDICTION.match_key]["forecast"]["home"] == 0.2


# Endpoints


def make_client(tmp_path, **settings) -> TestClient:
    return TestClient(create_app(Settings(database=tmp_path / "app.sqlite3", train_in_web=False, **settings)))


def test_health_endpoints(tmp_path):
    with make_client(tmp_path) as client:
        assert client.get("/health").json() == {"status": "ok", "database": "sqlite"}
        assert client.get("/health/ready").status_code == 200
        client.app.state.database.is_healthy = lambda: False
        assert client.get("/health/ready").status_code == 503
        assert client.get("/health").status_code == 200


def test_cors_allows_only_configured_origins(tmp_path):
    with make_client(tmp_path, cors_origins=("https://site.example",)) as client:
        allowed = client.get("/api/status", headers={"Origin": "https://site.example"})
        other = client.get("/api/status", headers={"Origin": "https://evil.example"})
    assert allowed.headers["access-control-allow-origin"] == "https://site.example"
    assert "access-control-allow-origin" not in other.headers


def test_settings_read_deployment_variables():
    env = {"DATABASE_URL": "postgresql://u:hidden@h/db", "CORS_ORIGINS": "https://a.app/, https://b.app",
           "TRAIN_IN_WEB": "false"}  # fmt: skip
    settings = Settings.from_env(env)
    assert settings.cors_origins == ("https://a.app", "https://b.app") and not settings.train_in_web
    assert "hidden" not in repr(settings)
    assert Settings.from_env({}).database_url is None


def test_track_record_switches_from_preview_to_live(tmp_path):
    with make_client(tmp_path) as client:
        preview = client.get("/api/track-record").json()
        assert preview["mode"] == "preview" and "Back-test" in preview["label"] and preview["matches"] == 380
        assert all(row["locked_at"] is None for row in preview["history"])
        ledger = Ledger(client.app.state.database, Clock())
        ledger.lock(PREDICTION)
        waiting = client.get("/api/track-record").json()
        assert waiting["mode"] == "preview" and len(waiting["locked"]) == 1
        ledger.grade(RESULT)
        live = client.get("/api/track-record").json()
    assert live["mode"] == "live" and live["matches"] == 1 and live["locked"] == []
    assert live["history"][0]["outcome"] == "away" and live["history"][0]["model_version"] == MODEL_VERSION
    assert {row["model_version"] for row in preview["history"]} == {MODEL_VERSION}
    assert live["summary"][0]["log_loss"] == pytest.approx(-np.log(0.55))


def test_pending_components_are_named_and_never_replaced(monkeypatch):
    def stub(*args):
        raise NotImplementedError

    monkeypatch.setattr(track_record, "ranked_probability_score", stub)
    monkeypatch.setattr(track_record, "devig_closing_odds", stub)
    record = track_record.track_record([])
    assert record["pending"] == ["ranked_probability_score", "devig_closing_odds"]
    model, market, _ = record["summary"]
    assert model["log_loss"] and model["rps"] is None and market["log_loss"] is None


def test_bundled_preview_can_be_scored_completely():
    """Every score of the real preview file, with the real scoring functions."""
    record = track_record.track_record([])
    assert record["pending"] == [] and record["market_matches"] == 380
    for row in record["summary"]:
        assert None not in row.values(), row
    model, market, even = (row["rps"] for row in record["summary"])
    assert market < model < even


def test_scores_appear_once_the_components_exist(monkeypatch):
    monkeypatch.setattr(track_record, "ranked_probability_score", lambda p, o: np.full(len(o), 0.2))
    monkeypatch.setattr(track_record, "devig_closing_odds", lambda odds: np.full_like(odds, 1 / 3))
    record = track_record.track_record([])
    assert record["pending"] == [] and record["market_matches"] == 380
    assert record["cumulative"][-1]["market_rps"] == pytest.approx(0.2)
    assert sum(row["count"] for row in record["calibration"]) == 3 * 380


def test_published_fixtures_show_without_a_live_key(tmp_path):
    kickoff = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)).to_pydatetime(warn=False)
    with make_client(tmp_path) as client:
        publish(Store(client.app.state.database), [published_entry("Hull", "Leeds", kickoff, FORECAST, False)])
        (match,) = client.get("/api/matches").json()["live"]
        poller = client.app.state.poller
        snapshot = poller.snapshot(poller.matches()[0])
    assert (match["home_team"], match["status"]) == ("Hull", "scheduled")
    assert snapshot["pre_match"]["home"] == 0.2


def test_methodology_reports_component_status(tmp_path):
    with make_client(tmp_path) as client:
        body = client.get("/api/methodology").json()
    assert set(body["components"]) == {"dixon_coles", "walk_forward_splits", "rps", "devig", "in_play"}
    assert body["backtest"][0]["model"] == "Naive Baseline"
