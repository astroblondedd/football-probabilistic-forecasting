"""The running season: completed results, remaining fixtures and causal ratings.

Kept apart from the seven scored seasons, so refreshing it never changes the back-test.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import CURRENT_SEASON, PROCESSED_DIR, RAW_DIR, REPORTS_DIR, season_label
from src.data import understat
from src.data.audit import AuditReport, run_audit
from src.data.canonical import KEYS, build_canonical
from src.data.clubelo import _download_snapshots
from src.data.elo_join import attach_elo
from src.data.fetch import SourceUnavailable, cached_download
from src.data.football_data import URL, parse_results, season_code
from src.data.promoted import ASSUMED, add_promoted_ratings, promoted_prior
from src.data.teams import CLUB_ALIASES

LOGGER = logging.getLogger(__name__)
HISTORY = [
    "season", "kickoff", "home_team", "away_team", "home_goals", "away_goals", "result", "home_xg", "away_xg",
]  # fmt: skip
ELO_COLUMNS = [
    "elo_home", "elo_away", "elo_age_home", "elo_age_away", "elo_source_home", "elo_source_away",
]  # fmt: skip


@dataclass(frozen=True)
class CurrentSeason:
    matches: pd.DataFrame  # completed, canonical columns, strictly pre-match Elo
    fixtures: pd.DataFrame  # not yet played: season, kickoff, home_team, away_team
    snapshots: pd.DataFrame  # Elo snapshots including promoted clubs' starting ratings
    prior: float  # starting Elo of an average promoted club
    notes: dict[str, str]
    audit: AuditReport


def load_current_season(archive: pd.DataFrame, snapshots: pd.DataFrame, season: int = CURRENT_SEASON) -> CurrentSeason:
    """Download the season so far and rate every match using earlier matches only."""
    results, results_note = load_results(season)
    schedule = load_schedule(season)
    factor = understat.xg_scale_factor(archive, understat.load_fpl(understat.FPL_OVERLAP_SEASON))
    played = schedule.dropna(subset=["xg_home_goals", "home_xg", "away_xg"]).copy()
    played[["home_xg", "away_xg"]] *= factor
    played["xg_source"] = "fpl_core_rescaled"
    clubs = first_matches(schedule)
    snapshots = add_missing_clubs(snapshots, set(clubs["team"]))
    prior = promoted_prior(archive, season)
    previous = set(archive.loc[archive["season"] == season - 1, "home_team"])
    snapshots, notes = add_promoted_ratings(snapshots, clubs, previous, prior)
    joined = build_canonical(results, played[understat.XG_COLUMNS], snapshots)
    provenance = {
        "results_and_odds": {"used": "Football-Data.co.uk", "note": results_note},
        "xg": {"used": "fpl_core_rescaled", "note": f"multiplied by {factor:.3f}"},
        "elo": {"used": "archived Club Elo snapshots", "note": " ".join(notes.values()) or "no promoted clubs"},
    }
    rated = _rate_with_history(joined.matches, archive, snapshots)
    audit = run_audit(results, played, type(joined)(rated, joined.results_without_xg, joined.xg_without_results),
                      provenance, in_progress=True)  # fmt: skip
    audit.raise_on_blockers()
    done = pd.MultiIndex.from_frame(pd.concat([results[KEYS], played[KEYS]]))
    waiting = schedule[~pd.MultiIndex.from_frame(schedule[KEYS]).isin(done) & schedule["xg_home_goals"].isna()]
    fixtures = waiting.assign(kickoff=waiting["xg_kickoff"].dt.tz_localize("UTC"))[["season", "kickoff", *KEYS[1:]]]
    return CurrentSeason(rated, fixtures.sort_values("kickoff").reset_index(drop=True), snapshots, prior, notes, audit)


def load_results(season: int) -> tuple[pd.DataFrame, str]:
    """Completed matches from Football-Data. A failed refresh reuses the last download."""
    code = season_code(season)
    path = RAW_DIR / "football_data" / f"E0_{code}.csv"
    fresh = _refresh_or_reuse(lambda: cached_download(URL.format(code=code), path, refresh=True), path)
    results = parse_results(path, season)
    unplayed = results["result"].isna()
    if unplayed.any():
        LOGGER.info("%d rows without a result yet were set aside", unplayed.sum())
    return results[~unplayed].reset_index(drop=True), "refreshed" if fresh else "refresh failed, last download used"


def load_schedule(season: int) -> pd.DataFrame:
    """All league fixtures from FPL-Core, with xG and scores where already played."""
    path = RAW_DIR / "fpl_core" / f"matches_{season}.csv"
    _refresh_or_reuse(lambda: understat.load_fpl(season, refresh=True), path)
    schedule = understat.load_fpl(season)
    repeated = schedule.duplicated(KEYS, keep="last")
    if repeated.any():
        LOGGER.warning("%d fixtures listed twice; the later listing was kept", repeated.sum())
    unknown = sorted((set(schedule["home_team"]) | set(schedule["away_team"])) - set(CLUB_ALIASES))
    if unknown:
        LOGGER.warning("Clubs missing from the shared name list: %s", ", ".join(unknown))
    return schedule[~repeated].reset_index(drop=True)


def _refresh_or_reuse(download: Callable[[], object], cached: Path) -> bool:
    try:
        download()
    except SourceUnavailable as error:
        if not cached.exists():
            raise
        LOGGER.warning("%s; using the last download", error)
        return False
    return True


def first_matches(schedule: pd.DataFrame) -> pd.DataFrame:
    """Each club's first kickoff of the season."""
    sides = [schedule[[f"{s}_team", "xg_kickoff"]].set_axis(["team", "first_kickoff"], axis=1) for s in ("home", "away")]
    first = pd.concat(sides).groupby("team", as_index=False)["first_kickoff"].min()
    return first.assign(first_kickoff=first["first_kickoff"].dt.tz_localize("UTC"))


def add_missing_clubs(snapshots: pd.DataFrame, clubs: set[str]) -> pd.DataFrame:
    """Look up clubs the archive table never needed, such as first-time promotions."""
    missing = clubs - set(snapshots["team"])
    if not missing:
        return snapshots
    try:
        extra, _ = _download_snapshots(missing)
    except SourceUnavailable as error:
        LOGGER.warning("No Elo download for %s (%s)", ", ".join(sorted(missing)), error)
        return snapshots
    return pd.concat([snapshots, extra], ignore_index=True)


def _rate_with_history(matches: pd.DataFrame, archive: pd.DataFrame, snapshots: pd.DataFrame) -> pd.DataFrame:
    """Recompute Elo over all seasons, so results since the last snapshot are carried forward."""
    rated = attach_elo(join_history(archive, matches), snapshots)
    ratings = rated.loc[rated["season"].isin(matches["season"].unique()), [*KEYS, *ELO_COLUMNS]]
    return matches.drop(columns=ELO_COLUMNS).merge(ratings, on=KEYS, how="left", validate="one_to_one")


def join_history(archive: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([archive[HISTORY], matches[HISTORY]]).sort_values("kickoff").reset_index(drop=True)


def ratings_before(history: pd.DataFrame, snapshots: pd.DataFrame, clubs: list[str], day: pd.Timestamp) -> pd.Series:
    """Elo of each club on ``day``, using only matches played earlier."""
    dummy = pd.DataFrame({"home_team": clubs, "away_team": clubs, "kickoff": day, "result": "D"})
    table = pd.concat([history[history["kickoff"] < day], dummy], ignore_index=True)
    rated = attach_elo(table, snapshots).iloc[-len(clubs):]
    return rated.set_index("home_team")["elo_home"].sort_values(ascending=False)


def update_current_season() -> CurrentSeason:
    """Refresh, audit, report and save. Used by the command line and the weekly job."""
    archive = pd.read_parquet(PROCESSED_DIR / "matches.parquet")
    season = load_current_season(archive, read_snapshots())
    label = season_label(CURRENT_SEASON)
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / f"mismatch_audit_{label}.md").write_text(season.audit.to_markdown(), encoding="utf-8")
    season.matches.to_parquet(PROCESSED_DIR / "current_season.parquet", index=False)
    save_snapshots(season.snapshots)
    print(season.audit.to_text())
    last = season.matches["kickoff"].max()
    clubs = sorted(set(season.matches["home_team"]) | set(season.matches["away_team"]))
    ratings = ratings_before(join_history(archive, season.matches), season.snapshots, clubs, last + pd.Timedelta(days=1))
    print(f"\n{label}: {len(season.matches)} matches to {last:%d %b %Y}, {len(season.fixtures)} still to play")
    print("Elo after the latest match:")
    print(ratings.round(0).astype(int).to_string(header=False))
    return season


def read_snapshots() -> pd.DataFrame:
    """The full download or the compact committed copy, whichever was written last."""
    raw, compact = RAW_DIR / "clubelo" / "snapshots.csv", PROCESSED_DIR / "elo_snapshots.parquet"
    if not raw.exists() or (compact.exists() and compact.stat().st_mtime > raw.stat().st_mtime):
        return pd.read_parquet(compact)
    return pd.read_csv(raw, parse_dates=["effective_date"])


def save_snapshots(snapshots: pd.DataFrame) -> None:
    """Published ratings only, from just before the first season."""
    published = snapshots[(snapshots["elo_source"] != ASSUMED) & (snapshots["effective_date"] >= "2019-06-01")]
    published.to_parquet(PROCESSED_DIR / "elo_snapshots.parquet", index=False)
