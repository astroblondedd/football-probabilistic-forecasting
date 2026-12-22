"""Replay Mode, the SSE stream, the in-play model and the what-if simulator."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import inplay
from app.api.analysis import analyse
from app.api.domain import MarketOdds, MatchState, TeamStats
from app.api.goal_rates import implied_goal_rates
from app.api.inplay import XG_PER_SHOT, live_forecast
from app.api.main import create_app
from app.api.replay import load_replays
from app.api.settings import Settings
from app.api.whatif import Scenario, simulate

FINAL_SCORES = {
    "man-city-arsenal-2024": (2, 2),
    "newcastle-west-ham-2024": (4, 3),
    "everton-brentford-2022": (2, 3),
}
OUTCOMES = ("home", "draw", "away")


@pytest.fixture
def client(tmp_path):
    """No keys configured: exactly what a new user has."""
    with TestClient(create_app(Settings(database=tmp_path / "app.sqlite3"))) as test_client:
        yield test_client


def read_stream(client: TestClient, url: str, **kwargs) -> list[tuple[str, dict]]:
    response = client.get(url, **kwargs)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = []
    for block in response.text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((fields["event"], json.loads(fields["data"])))
    return events


@pytest.mark.parametrize(("match_id", "score"), FINAL_SCORES.items())
def test_stream_replays_the_whole_match(client, match_id, score):
    events = read_stream(client, f"/api/replay/{match_id}/stream?speed=1000")
    final_clock = load_replays()[match_id].final_clock
    assert [name for name, _ in events] == ["init"] + ["tick"] * final_clock + ["end"]
    snapshots = [data["snapshot"] for _, data in events[:-1]]
    assert [s["match"]["clock"] for s in snapshots] == list(range(final_clock + 1))
    goals = [s["match"]["score_home"] + s["match"]["score_away"] for s in snapshots]
    assert goals[0] == 0 and (np.diff(goals) >= 0).all()
    last = snapshots[-1]["match"]
    assert (last["score_home"], last["score_away"], last["status"]) == (*score, "finished")
    for snapshot in snapshots:
        values = snapshot["probabilities"]
        assert sum(values[name] for name in OUTCOMES) == pytest.approx(1)
        assert values["over_2_5"] + values["under_2_5"] == pytest.approx(1)


def test_stream_can_start_anywhere_and_resume(client):
    url = "/api/replay/man-city-arsenal-2024/stream?speed=1000"
    started = read_stream(client, f"{url}&start=60")
    assert started[0][1]["snapshot"]["match"]["clock"] == 60 and len(started[0][1]["timeline"]) == 61
    resumed = read_stream(client, f"{url}&start=60", headers={"Last-Event-ID": "90"})
    assert resumed[0][1]["snapshot"]["match"]["clock"] == 90


def test_replay_never_reveals_the_future():
    for replay in load_replays().values():
        for clock in range(replay.final_clock + 1):
            state = replay.state_at(clock)
            assert all(event.clock <= clock for event in state.events)
            assert len(replay.snapshot(clock)["match"]["events"]) <= len(state.events)


def test_replay_events_are_realistic_and_estimates_are_flagged():
    for replay in load_replays().values():
        kinds = [event.kind for event in replay.events]
        assert kinds.count("shot") >= 15 and "red" in kinds and "yellow" in kinds
        for event in replay.events:
            assert event.time_estimated == (event.kind == "yellow")


def test_works_without_any_api_key(client):
    status = client.get("/api/status").json()
    assert not status["live_enabled"] and not status["odds_enabled"]
    matches = client.get("/api/matches").json()
    assert {match["id"] for match in matches["replay"]} == set(FINAL_SCORES)
    assert matches["live"] == []
    assert client.get("/api/replay/nope/stream").status_code == 404
    assert client.get("/api/live/nope/stream").status_code == 404


def test_what_if_changes_the_forecast_in_the_right_direction(client):
    body = {"mode": "replay", "match_id": "man-city-arsenal-2024", "clock": 30}
    goal = client.post("/api/what-if", json=body | {"scenario": {"home_goals": 1}}).json()
    assert goal["score"] == [2, 1] and goal["after"]["home"] > goal["before"]["home"]
    card = client.post("/api/what-if", json=body | {"scenario": {"home_reds": 1}}).json()
    assert card["after"]["home"] < card["before"]["home"]
    assert client.post("/api/what-if", json=body | {"scenario": {"home_goals": 9}}).status_code == 422
    finished = client.post("/api/what-if", json=body | {"clock": 130, "scenario": {}})
    assert finished.status_code == 409


def at(minute: int, **stats) -> MatchState:
    """Man City 1-2 Arsenal in play, with chosen team statistics."""
    sides = {f"{side}_stats": TeamStats(**stats.get(side, {})) for side in ("home", "away")}
    return MatchState("m", "Man City", "Arsenal", "", "live", minute, "", 1, 2, **sides)


def test_replay_reflects_the_red_card_and_second_half_pressure():
    replay = load_replays()["man-city-arsenal-2024"]
    state = replay.state_at(80)
    assert (state.away_stats.red_cards, state.home_stats.shots > 20) == (1, True)
    eleven = replace(state, away_stats=replace(state.away_stats, red_cards=0))
    assert live_forecast(replay.forecast, state).away < live_forecast(replay.forecast, eleven).away
    # City keep adding chances after half-time, which the model without statistics cannot see.
    first_half, now = replay.state_at(46), state
    lift = [
        live_forecast(replay.forecast, s).home / live_forecast(replay.forecast, s, use_stats=False).home
        for s in (first_half, now)
    ]
    assert lift[1] > lift[0]


def test_shots_stand_in_for_missing_xg():
    forecast = load_replays()["man-city-arsenal-2024"].forecast
    many, few = {"home": {"shots": 25}, "away": {"shots": 2}}, {"home": {"shots": 2}, "away": {"shots": 2}}
    assert live_forecast(forecast, at(70, **many)).home > live_forecast(forecast, at(70, **few)).home
    explicit = {"home": {"shots": 2, "xg": 25 * XG_PER_SHOT}, "away": {"shots": 9, "xg": 2 * XG_PER_SHOT}}
    assert live_forecast(forecast, at(70, **explicit)) == live_forecast(forecast, at(70, **many))
    assert live_forecast(forecast, at(70)) == live_forecast(forecast, at(70, **many), use_stats=False)


def test_snapshots_no_longer_mention_a_placeholder():
    assert "placeholder" not in json.dumps(load_replays()["man-city-arsenal-2024"].snapshot(30)).lower()


def test_market_panel_states_whether_margin_is_included(monkeypatch):
    replay = load_replays()["man-city-arsenal-2024"]

    def stub(odds):
        raise NotImplementedError

    monkeypatch.setattr(inplay, "devig_closing_odds", stub)
    kickoff = replay.snapshot(0)["market"]
    assert kickoff["source"] == "Pinnacle closing odds" and not kickoff["margin_removed"]
    assert sum(row["market"] for row in kickoff["rows"]) == pytest.approx(1 + kickoff["margin"])
    assert replay.snapshot(30)["market"]["source"] == "Simulated from closing odds"
    assert replay.snapshot(replay.final_clock)["market"] is None


def test_goal_rates_reproduce_the_forecast_closely():
    from src.models.dixon_coles import outcome_probabilities

    for target in ([0.61, 0.18, 0.21], [0.33, 0.29, 0.38], [0.85, 0.10, 0.05]):
        home, away = implied_goal_rates(*target)
        fitted = outcome_probabilities(np.array([home]), np.array([away]), 0.0)[0]
        np.testing.assert_allclose(fitted, target, atol=0.03)


def test_simulated_market_starts_from_real_prices():
    replay = load_replays()["newcastle-west-ham-2024"]
    odds = inplay.simulated_market(replay.closing_odds, replay.state_at(1))
    assert isinstance(odds, MarketOdds)
    assert odds.home == pytest.approx(replay.closing_odds.home, rel=0.05)


def test_empty_scenario_changes_nothing():
    replay = load_replays()["everton-brentford-2022"]
    result = simulate(replay.forecast, replay.state_at(50), Scenario())
    assert result["before"] == result["after"]


def test_events_in_the_same_minute_share_the_swing():
    """Gabriel scored and Trossard was sent off in the same stoppage-time minute."""
    replay = load_replays()["man-city-arsenal-2024"]
    since_44 = [point for point in replay.timeline if 44 <= point["clock"] <= 60]
    swing = next(insight for insight in analyse(replay.state_at(60), since_44, None) if insight.kind == "turning_point")
    assert "Gabriel's goal" in swing.body and "Trossard's red card" in swing.body
