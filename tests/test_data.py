"""Join integrity, reconciliation and audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import PROCESSED_DIR, RAW_DIR, SEASONS
from src.data import understat
from src.data.audit import DataIntegrityError, run_audit
from src.data.canonical import add_closing_odds, build_canonical, chronological_matchweek
from src.data.clubelo import ARCHIVE_VALID_UNTIL, parse_archive, parse_mirror
from src.data.elo_join import attach_elo, elo_change, local_day
from src.data.fetch import SourceUnavailable
from src.data.football_data import parse_kickoff


def audit(results, xg, joined):
    return run_audit(results, xg, joined, {})


def counts(report) -> dict[str, int]:
    return {check.name: check.count for check in report.checks}


def test_clean_join_keeps_every_row(sources):
    joined = build_canonical(*sources)
    assert len(joined.matches) == len(sources[0])
    assert joined.results_without_xg.empty and joined.xg_without_results.empty


def test_missing_xg_is_kept_and_reported(sources):
    results, xg, snapshots = sources
    joined = build_canonical(results, xg.iloc[3:], snapshots)
    assert len(joined.matches) == len(results)
    assert counts(audit(results, xg.iloc[3:], joined))["Results without xG"] == 3


def test_unmapped_team_name_blocks_the_pipeline(sources):
    results, xg, snapshots = sources
    xg = xg.replace({"home_team": {"Leeds": "Leeds Utd"}})
    report = audit(results, xg, build_canonical(results, xg, snapshots))
    assert counts(report)["Unmapped xG team names"] == 1
    assert counts(report)["xG rows without a result"] == 15
    with pytest.raises(DataIntegrityError, match="Unmapped"):
        report.raise_on_blockers()


def test_duplicate_fixture_is_reported(sources):
    results, xg, snapshots = sources
    xg = pd.concat([xg, xg.iloc[[0]]], ignore_index=True)
    report = audit(results, xg, build_canonical(results, xg, snapshots))
    assert counts(report)["Duplicate fixtures (xG)"] == 1
    assert "Rows gained or lost in join" in [check.name for check in report.blockers()]


def test_score_and_date_disagreements_are_reported(sources):
    results, xg, snapshots = sources
    xg = xg.copy()
    xg.loc[0, "xg_home_goals"] += 1
    xg.loc[1, "xg_kickoff"] += pd.Timedelta(days=5)
    found = counts(audit(results, xg, build_canonical(results, xg, snapshots)))
    assert found["Scores differ between sources"] == 1
    assert found["Dates differ by > 1 day"] == 1


def test_closing_odds_fall_back_per_match_and_never_mix_books(matches):
    frame = matches.copy()
    frame.loc[0, "pinnacle_draw"] = np.nan
    frame.loc[1, ["pinnacle_home", "bet365_home"]] = np.nan
    frame["bet365_home"] = frame["bet365_home"].where(frame.index != 0, 2.2)
    chosen = add_closing_odds(frame)
    assert list(chosen["close_source"].iloc[:3]) == ["bet365", "missing", "pinnacle"]
    assert chosen.loc[0, ["close_home", "close_draw"]].tolist() == [2.2, 3.4]
    assert chosen.loc[1, ["close_home", "close_draw", "close_away"]].isna().all()


def test_matchweek_groups_weekend_and_midweek_by_date_played():
    days = ["2024-08-16", "2024-08-19", "2024-08-20", "2024-08-22", "2024-08-23"]
    kickoff = pd.Series(pd.to_datetime(days).tz_localize("UTC") + pd.Timedelta(hours=19))
    assert chronological_matchweek(kickoff).tolist() == [1, 1, 2, 2, 3]


def test_kickoff_converts_uk_summer_and_winter_time():
    parsed = parse_kickoff(pd.Series(["09/08/2019", "26/12/2019"]), pd.Series(["20:00", "15:00"]))
    assert parsed.dt.hour.tolist() == [19, 15]


def test_elo_ignores_a_snapshot_dated_on_matchday(sources):
    results, _, snapshots = sources
    first = results.sort_values("kickoff").iloc[[0]]
    leaked = pd.DataFrame(
        {"team": first["home_team"], "effective_date": local_day(first["kickoff"].iloc[0]),
         "elo": 9999.0, "elo_source": "leak"}
    )  # fmt: skip
    joined = attach_elo(first, pd.concat([snapshots, leaked]))
    assert joined["elo_home"].iloc[0] < 2000


def test_elo_catch_up_uses_only_matches_since_the_snapshot():
    kickoff = pd.to_datetime(["2024-01-06 15:00", "2024-01-13 15:00"]).tz_localize("UTC")
    fixtures = pd.DataFrame(
        {"kickoff": kickoff, "home_team": "Leeds", "away_team": "Fulham", "result": ["H", "D"]}
    )
    snapshots = pd.DataFrame(
        {"team": ["Leeds", "Fulham"], "effective_date": pd.Timestamp("2024-01-01"),
         "elo": 1700.0, "elo_source": "x"}
    )  # fmt: skip
    joined = attach_elo(fixtures, snapshots)
    gain = elo_change(1700, 1700, "H")
    assert joined["elo_home"].tolist() == pytest.approx([1700, 1700 + gain])
    assert joined["elo_away"].tolist() == pytest.approx([1700, 1700 - gain])


def test_elo_parsers_apply_cutoff_and_effective_date():
    archive = pd.DataFrame(
        {"date": ["2025-06-01", "2025-06-15"], "club": "Arsenal", "country": "ENG", "elo": 1900.0}
    )
    assert parse_archive(archive)["effective_date"].max() <= ARCHIVE_VALID_UNTIL
    mirror = pd.DataFrame({"Club": ["Arsenal"], "Country": "ENG", "Elo": 1.0, "From": "2024-01-02", "date": "2024-01-09"})
    assert parse_mirror(mirror)["effective_date"].iloc[0] == pd.Timestamp("2024-01-02")


def test_elo_mirror_keeps_the_corrected_rating_and_nothing_fetched_afterwards():
    """The day after a match the old rating (1900) is listed under the new date, then corrected."""
    scrapes = pd.DataFrame(
        {
            "Club": "Arsenal", "Country": "ENG",
            "Elo": [1910.0, 1900.0, 1910.0, 1950.0, 1890.0],
            "From": ["2026-01-09", "2026-01-09", "2026-01-09", "2026-01-18", "2025-12-01"],
            "date": ["2026-01-11", "2026-01-09", "2026-01-10", "2026-01-18", "2025-12-01"],
            "updated_at": ["2026-01-11 10:16:45", "2026-01-09 10:18:53", "2026-01-10 10:16:32",
                           "2026-01-18 10:16:00", "2026-01-11 10:17:00"],
        }
    )  # fmt: skip
    ratings = parse_mirror(scrapes).set_index("effective_date")["elo"]
    assert ratings.to_dict() == {pd.Timestamp("2026-01-09"): 1910.0, pd.Timestamp("2026-01-18"): 1950.0}


def test_shot_aggregation_uses_either_side_column_and_keeps_shotless_side():
    shots = pd.DataFrame(
        {
            "season": 2024.0, "match_id": ["1", "1", "2"], "h_a": ["h", None, None],
            "home_away": [None, "a", "h"], "xG": ["0.5", "0.2", "0.1"],
            "home_team": ["Manchester City", "Manchester City", "Leeds"],
            "away_team": ["Leeds", "Leeds", "Fulham"], "home_goals": 1, "away_goals": 0,
            "date": "2024-09-01 15:00:00",
        }
    )  # fmt: skip
    table = understat.aggregate_shots(shots).set_index("home_team")
    assert table.loc["Man City", ["home_xg", "away_xg"]].tolist() == [0.5, 0.2]
    assert table.loc["Leeds", "away_xg"] == 0.0


def test_understat_maintenance_page_triggers_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(understat, "fetch_bytes", lambda *_: b"<html>We will come back soon</html>")
    with pytest.raises(SourceUnavailable, match="non-JSON"):
        understat._download_league(2024, tmp_path / "league.json", refresh=True)


def test_understat_league_json_parser():
    match = {
        "isResult": True, "h": {"title": "Nottingham Forest"}, "a": {"title": "Arsenal"},
        "goals": {"h": "1", "a": "0"}, "xG": {"h": "0.9", "a": "1.4"}, "datetime": "2024-01-01 15:00:00",
    }  # fmt: skip
    table = understat.parse_league_json({"dates": [match, {"isResult": False}]}, 2023)
    assert table.loc[0, ["home_team", "home_xg"]].tolist() == ["Nott'm Forest", 0.9]


def test_xg_scale_factor_uses_only_shared_fixtures(sources):
    xg = sources[1]
    halved = xg.assign(home_xg=xg["home_xg"] / 2, away_xg=xg["away_xg"] / 2).iloc[5:]
    assert understat.xg_scale_factor(xg, halved) == pytest.approx(2.0)


@pytest.mark.skipif(
    not (PROCESSED_DIR / "matches.parquet").exists() or not (RAW_DIR / "football_data").exists(),
    reason="run `python -m src.cli` first",
)
def test_real_canonical_table_is_complete():
    table = pd.read_parquet(PROCESSED_DIR / "matches.parquet")
    assert table.groupby("season").size().to_dict() == dict.fromkeys(SEASONS, 380)
    assert not table.duplicated(["season", "home_team", "away_team"]).any()
    required = ["home_xg", "away_xg", "elo_home", "elo_away", "close_home", "close_draw", "close_away"]
    assert table[required].notna().all().all()
    assert (table[["elo_age_home", "elo_age_away"]] > 0).all().all()
