"""2026-27 ingestion, promoted clubs and stoppage-time prices."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.api.providers.api_football import parse_fixture
from app.api.providers.odds_api import parse_event
from app.api.replay import load_replays
from src.config import PROCESSED_DIR, PROMOTED_RATING_WEIGHT
from src.data.audit import BLOCKER, run_audit
from src.data.canonical import build_canonical
from src.data.current_season import join_history, ratings_before
from src.data.elo_join import attach_elo
from src.data.football_data import parse_results
from src.data.promoted import ASSUMED, add_promoted_ratings, promoted_prior, shrink
from src.data.teams import CLUB_ALIASES, FPL_TO_CANONICAL, canonical_name, to_canonical

CLUBS_2026 = {
    "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton", "Chelsea", "Coventry", "Crystal Palace",
    "Everton", "Fulham", "Hull", "Ipswich", "Leeds", "Liverpool", "Man City", "Man United", "Newcastle",
    "Nott'm Forest", "Sunderland", "Tottenham",
}  # fmt: skip
PROVIDER_SPELLINGS = [
    ("Ipswich Town", "Ipswich"), ("Ipswich Town FC", "Ipswich"), ("Ipswich", "Ipswich"),
    ("Coventry City", "Coventry"), ("Coventry", "Coventry"), ("Hull City", "Hull"), ("Hull City AFC", "Hull"),
    ("Leeds United", "Leeds"), ("Leeds", "Leeds"), ("Sunderland AFC", "Sunderland"), ("Sunderland", "Sunderland"),
    ("Brighton and Hove Albion", "Brighton"), ("Brighton & Hove Albion", "Brighton"),
    ("AFC Bournemouth", "Bournemouth"), ("Nottingham Forest", "Nott'm Forest"), ("Spurs", "Tottenham"),
    ("Tottenham Hotspur", "Tottenham"), ("Manchester United", "Man United"), ("Manchester City", "Man City"),
    ("Newcastle United", "Newcastle"),
]  # fmt: skip


@pytest.mark.parametrize(("name", "expected"), PROVIDER_SPELLINGS)
def test_every_provider_spelling_resolves(name, expected):
    fixture = {
        "fixture": {"id": 1, "date": "2026-12-26T15:00:00+00:00", "status": {"short": "NS", "elapsed": None}},
        "teams": {"home": {"id": 1, "name": name}, "away": {"id": 2, "name": "Arsenal"}},
        "goals": {"home": None, "away": None},
    }
    prices = [{"name": name, "price": 3.0}, {"name": "Draw", "price": 3.3}, {"name": "Arsenal", "price": 2.4}]
    event = {"home_team": name, "away_team": "Arsenal", "bookmakers": [{"markets": [{"key": "h2h", "outcomes": prices}]}]}
    assert parse_fixture(fixture).home_team == expected
    assert parse_event(event).home_team == expected


def test_club_list_covers_the_season_and_has_no_conflicts():
    assert set(CLUB_ALIASES) >= CLUBS_2026
    assert all(canonical_name(alias) == club for club, aliases in CLUB_ALIASES.items() for alias in aliases)
    assert set(to_canonical(pd.Series(["Coventry City", "Hull City", "Ipswich Town"]), FPL_TO_CANONICAL)) < CLUBS_2026


def test_unknown_club_passes_through_for_reporting():
    assert canonical_name(" Real Madrid ") == "Real Madrid"


def test_results_file_without_pinnacle_columns_still_loads(tmp_path):
    path = tmp_path / "E0.csv"
    path.write_text(
        "Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,B365CH,B365CD,B365CA\n"
        "21/08/2026,20:00,Arsenal,Coventry,2,0,H,1.2,7,13\n"
    )
    row = parse_results(path, 2026).iloc[0]
    assert row["bet365_home"] == 1.2 and np.isnan(row["pinnacle_home"])
    assert row["kickoff"] == pd.Timestamp("2026-08-21 19:00", tz="UTC")


def test_running_season_is_not_blocked_for_being_incomplete(sources):
    results, xg, snapshots = sources
    late = results.iloc[:-1]  # the results file lags one match behind the xG source
    joined = build_canonical(late, xg, snapshots)
    assert run_audit(late, xg, joined, {}).blockers()
    report = run_audit(late, xg, joined, {}, in_progress=True)
    assert not report.blockers()
    assert next(c for c in report.checks if c.name == "xG rows without a result").count == 1


def test_prior_uses_only_earlier_promotions():
    rated = pd.DataFrame(
        {
            "season": [2019, 2020, 2021], "kickoff": pd.date_range("2019-08-10", periods=3, freq="365D", tz="UTC"),
            "home_team": ["A", "A", "A"], "away_team": ["B", "C", "D"],
            "elo_home": 1800.0, "elo_away": [1700.0, 1600.0, 1000.0],
        }
    )  # fmt: skip
    assert promoted_prior(rated, before_season=2021) == 1600.0
    assert promoted_prior(rated, before_season=2022) == 1300.0


def test_promoted_ratings_shrink_or_start_at_the_prior():
    snapshots = pd.DataFrame(
        {"team": ["Hull", "Leeds"], "effective_date": pd.to_datetime(["2026-01-05", "2026-01-05"]),
         "elo": [1500.0, 1750.0], "elo_source": "clubelo_daily_mirror"}
    )  # fmt: skip
    clubs = pd.DataFrame({"team": ["Coventry", "Hull", "Leeds"], "first_kickoff": pd.Timestamp("2026-08-22 14:00", tz="UTC")})
    result, notes = add_promoted_ratings(snapshots, clubs, {"Leeds"}, prior=1640.0)
    start = result[result["elo_source"] == ASSUMED].set_index("team")["elo"]
    assert start.to_dict() == {"Coventry": 1640.0, "Hull": 1640.0 - PROMOTED_RATING_WEIGHT * 140.0}
    assert set(notes) == {"Coventry", "Hull"}
    assert shrink(np.nan, 1640.0) == 1640.0


@pytest.fixture(scope="module")
def current() -> tuple[pd.DataFrame, pd.DataFrame]:
    path = PROCESSED_DIR / "current_season.parquet"
    if not path.exists():
        pytest.skip("run `python -m src.cli --current-season` first")
    return pd.read_parquet(PROCESSED_DIR / "matches.parquet"), pd.read_parquet(path)


def test_saved_season_is_reconciled_and_rated(current):
    _, season = current
    assert len(season) >= 160 and set(season["home_team"]) == CLUBS_2026
    assert not season.duplicated(["home_team", "away_team"]).any()
    assert season[["elo_home", "elo_away", "home_goals", "away_goals", "close_home"]].notna().all().all()


def test_ratings_ignore_later_results(current):
    """Flipping every result from match t on must not move any rating up to and including t."""
    archive, season = current
    history = join_history(archive[archive["season"] == 2025], season)
    ids = pd.unique(history["home_team"])
    snapshots = pd.DataFrame({"team": ids, "effective_date": pd.Timestamp("2025-07-01"), "elo": 1700.0, "elo_source": "x"})
    cut = len(history) - 60
    changed = history.copy()
    later = changed["kickoff"] >= changed["kickoff"].iloc[cut]
    changed.loc[later, "result"] = changed.loc[later, "result"].map({"H": "A", "A": "H", "D": "H"})
    before = [attach_elo(table, snapshots)[["elo_home", "elo_away"]].iloc[: cut + 1] for table in (history, changed)]
    pd.testing.assert_frame_equal(*before)
    day = history["kickoff"].iloc[cut]
    pd.testing.assert_series_equal(*(ratings_before(t, snapshots, list(ids), day) for t in (history, changed)))


# Stoppage time


@pytest.mark.parametrize("match_id", list(load_replays()))
def test_outcomes_never_collapse_before_full_time(match_id):
    replay = load_replays()[match_id]
    for clock in range(80, replay.final_clock):
        snapshot = replay.snapshot(clock)
        values = [snapshot["probabilities"][name] for name in ("home", "draw", "away")]
        assert min(values) > 0 and max(values) < 1, clock
        prices = [round(row["odds"], 2) for row in snapshot["market"]["rows"]]
        assert len(set(prices)) == 3, (clock, prices)
    final = replay.snapshot(replay.final_clock)["probabilities"]
    assert sorted(final[name] for name in ("home", "draw", "away")) == [0, 0, 1]


def test_time_keeps_running_through_stoppage_time():
    from app.api.inplay import model_minute

    replay = load_replays()["man-city-arsenal-2024"]
    minutes = [model_minute(replay.state_at(clock)) for clock in range(replay.final_clock + 1)]
    assert minutes[0] == 0 and minutes[-1] == 90
    assert minutes[90] < 84 and max(minutes[:-1]) < 89
    assert all(later >= earlier for earlier, later in zip(minutes, minutes[1:], strict=False))
