"""Match-level xG: Understat, with archived and rescaled fallbacks.

Fallback order when understat.com cannot serve a season:

1. Archived Understat shots (worldfootballR_data), summed per match. Only seasons
   with a complete set of fixtures are used.
2. FPL-Core-Insights match xG, a *different provider*. It is rescaled to Understat's
   level using a season both cover that finished before the season being filled.
"""

from __future__ import annotations

import io
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyreadr

from src.config import MATCHES_PER_SEASON, RAW_DIR, season_label
from src.data.fetch import (
    SourceUnavailable,
    cached_download,
    fetch_bytes,
    record_source,
    write_atomic,
)
from src.data.teams import FPL_TO_CANONICAL, UNDERSTAT_TO_CANONICAL, to_canonical

LOGGER = logging.getLogger(__name__)
UNDERSTAT_URL = "https://understat.com/getLeagueData/EPL/{season}"
SHOTS_URL = (
    "https://github.com/JaseZiv/worldfootballR_data/releases/download/"
    "understat_shots/epl_shot_data.rds"
)
FPL_URL = "https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/data/"
FPL_MATCH_PATHS = {
    2024: "2024-2025/matches/GW{gw}/matches.csv",
    2025: "2025-2026/By%20Gameweek/GW{gw}/matches.csv",
    2026: "2026-2027/By%20Gameweek/GW{gw}/matches.csv",
}
FPL_TEAM_PATHS = {
    2024: "2024-2025/teams/teams.csv",
    2025: "2025-2026/teams.csv",
    2026: "2026-2027/teams.csv",
}
FPL_OVERLAP_SEASON = 2024
CACHED_FALLBACK = "cached fallback in use, --refresh retries the live site"
XG_COLUMNS = [
    "season", "home_team", "away_team", "home_xg", "away_xg",
    "xg_home_goals", "xg_away_goals", "xg_kickoff", "xg_source",
]  # fmt: skip


def load_xg(seasons: tuple[int, ...], refresh: bool = False) -> pd.DataFrame:
    """Load xG for each season from the best source that can supply it."""
    live, failure = _load_live(seasons, refresh)
    missing = [season for season in seasons if season not in live]
    frames = list(live.values())
    if missing:
        LOGGER.warning("Understat not used (%s); using fallbacks.", failure)
        frames += _load_fallbacks(missing, refresh)
    table = pd.concat(frames, ignore_index=True)[XG_COLUMNS]
    if failure != CACHED_FALLBACK:  # keep the original reason on cached runs
        used = "; ".join(sorted(table["xg_source"].unique()))
        note = f"understat.com failed: {failure}" if missing else "primary source"
        record_source("xg", used, note)
    return table


def _load_live(
    seasons: tuple[int, ...], refresh: bool
) -> tuple[dict[int, pd.DataFrame], str]:
    """Try understat.com, stopping at the first failure (the whole site is down)."""
    fallback_cached = (RAW_DIR / "understat" / "epl_shot_data.rds").exists()
    loaded: dict[int, pd.DataFrame] = {}
    failure = CACHED_FALLBACK if fallback_cached and not refresh else ""
    for season in seasons:
        path = RAW_DIR / "understat" / f"league_{season}.json"
        if not path.exists() and fallback_cached and not refresh:
            continue
        try:
            loaded[season] = parse_league_json(_download_league(season, path, refresh), season)
        except SourceUnavailable as error:
            failure = str(error)
            break
    return loaded, failure


def _download_league(season: int, path: Path, refresh: bool) -> dict:
    if not path.exists() or refresh:
        headers = {
            "X-Requested-With": "XMLHttpRequest",
            "Referer": f"https://understat.com/league/EPL/{season}",
        }
        payload = fetch_bytes(UNDERSTAT_URL.format(season=season), headers)
        try:
            json.loads(payload)
        except ValueError as error:  # maintenance page is HTML served with status 200
            raise SourceUnavailable("understat.com returned a non-JSON page") from error
        write_atomic(path, payload)
    return json.loads(path.read_text("utf-8"))


def parse_league_json(payload: dict, season: int) -> pd.DataFrame:
    """Parse Understat's league endpoint into one row per played match."""
    played = [match for match in payload["dates"] if match["isResult"]]
    frame = pd.DataFrame(
        {
            "season": season,
            "home_team": [match["h"]["title"] for match in played],
            "away_team": [match["a"]["title"] for match in played],
            "home_xg": [float(match["xG"]["h"]) for match in played],
            "away_xg": [float(match["xG"]["a"]) for match in played],
            "xg_home_goals": [int(match["goals"]["h"]) for match in played],
            "xg_away_goals": [int(match["goals"]["a"]) for match in played],
            "xg_kickoff": pd.to_datetime([match["datetime"] for match in played]),
            "xg_source": "understat",
        }
    )
    return _canonicalise(frame, UNDERSTAT_TO_CANONICAL)


def _load_fallbacks(missing: list[int], refresh: bool) -> list[pd.DataFrame]:
    shots = load_shot_archive(refresh)
    counts = shots.groupby("season").size()
    complete = set(counts.index[counts == MATCHES_PER_SEASON])
    frames = [shots[shots["season"].isin(complete & set(missing))]]
    for season in sorted(set(missing) - complete):
        overlap = shots[shots["season"] == FPL_OVERLAP_SEASON]
        frames.append(load_rescaled_fpl(season, overlap, refresh))
    return frames


def load_shot_archive(refresh: bool = False) -> pd.DataFrame:
    """Match-level xG from the shot archive. The slow parse is cached as Parquet."""
    raw = RAW_DIR / "understat" / "epl_shot_data.rds"
    parsed = raw.with_name("shots_by_match.parquet")
    if parsed.exists() and not refresh:
        return pd.read_parquet(parsed)
    cached_download(SHOTS_URL, raw, refresh)
    matches = aggregate_shots(pyreadr.read_r(str(raw))[None])
    matches.to_parquet(parsed, index=False)
    return matches


def aggregate_shots(shots: pd.DataFrame) -> pd.DataFrame:
    """Sum shot xG to match level. A side with no recorded shots gets 0.0."""
    side = shots["h_a"].fillna(shots["home_away"])
    if side.isna().any():
        raise ValueError(f"{side.isna().sum()} shots have no home/away side")
    data = shots.assign(
        season=shots["season"].astype(int),
        home_xg=shots["xG"].astype(float).where(side == "h", 0.0),
        away_xg=shots["xG"].astype(float).where(side == "a", 0.0),
    )
    keys = ["season", "match_id", "home_team", "away_team"]
    matches = data.groupby(keys, as_index=False).agg(
        home_xg=("home_xg", "sum"),
        away_xg=("away_xg", "sum"),
        xg_home_goals=("home_goals", "first"),
        xg_away_goals=("away_goals", "first"),
        xg_kickoff=("date", "first"),
    )
    matches["xg_kickoff"] = pd.to_datetime(matches["xg_kickoff"])
    matches["xg_source"] = "understat_shots_archive"
    return _canonicalise(matches, UNDERSTAT_TO_CANONICAL)


def load_rescaled_fpl(
    season: int, understat_overlap: pd.DataFrame, refresh: bool
) -> pd.DataFrame:
    """FPL-Core xG for ``season``, scaled by a factor learnt on an earlier season."""
    if season <= FPL_OVERLAP_SEASON or season not in FPL_MATCH_PATHS:
        raise SourceUnavailable(f"No xG source covers {season_label(season)}")
    factor = xg_scale_factor(understat_overlap, load_fpl(FPL_OVERLAP_SEASON, refresh))
    LOGGER.info("FPL-Core to Understat xG scale factor: %.3f", factor)
    frame = load_fpl(season, refresh)
    frame[["home_xg", "away_xg"]] *= factor
    frame["xg_source"] = "fpl_core_rescaled"
    return frame


def xg_scale_factor(target: pd.DataFrame, source: pd.DataFrame) -> float:
    """Ratio of mean xG per match over fixtures present in both sources."""
    keys = ["season", "home_team", "away_team"]
    both = target.merge(source, on=keys, suffixes=("_target", "_source"))
    if both.empty:
        raise ValueError("No overlapping fixtures to estimate the xG scale")
    totals = {
        name: both[[f"home_xg_{name}", f"away_xg_{name}"]].to_numpy().sum()
        for name in ("target", "source")
    }
    return float(totals["target"] / totals["source"])


def load_fpl(season: int, refresh: bool = False) -> pd.DataFrame:
    """Premier League rows from FPL-Core-Insights, cached as one file per season."""
    matches_path = RAW_DIR / "fpl_core" / f"matches_{season}.csv"
    teams_path = RAW_DIR / "fpl_core" / f"teams_{season}.csv"
    cached_download(FPL_URL + FPL_TEAM_PATHS[season], teams_path, refresh)
    if not matches_path.exists() or refresh:
        urls = [FPL_URL + FPL_MATCH_PATHS[season].format(gw=gw) for gw in range(1, 39)]
        with ThreadPoolExecutor(6) as pool:
            parts = [pd.read_csv(io.BytesIO(raw)) for raw in pool.map(fetch_bytes, urls)]
        write_atomic(matches_path, pd.concat(parts).to_csv(index=False).encode("utf-8"))
    return parse_fpl(pd.read_csv(matches_path), pd.read_csv(teams_path), season)


def parse_fpl(matches: pd.DataFrame, teams: pd.DataFrame, season: int) -> pd.DataFrame:
    if "tournament" in matches:
        matches = matches[matches["tournament"] == "prem"]
    names = teams.set_index("code")["name"]
    kickoff = pd.to_datetime(matches["kickoff_time"], utc=True, format="mixed")
    frame = pd.DataFrame(
        {
            "season": season,
            "home_team": matches["home_team"].map(names),
            "away_team": matches["away_team"].map(names),
            "home_xg": matches["home_expected_goals_xg"].astype(float),
            "away_xg": matches["away_expected_goals_xg"].astype(float),
            "xg_home_goals": matches["home_score"],
            "xg_away_goals": matches["away_score"],
            "xg_kickoff": kickoff.dt.tz_localize(None),
            "xg_source": "fpl_core",
        }
    )
    return _canonicalise(frame, FPL_TO_CANONICAL)


def _canonicalise(frame: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    frame["home_team"] = to_canonical(frame["home_team"], mapping)
    frame["away_team"] = to_canonical(frame["away_team"], mapping)
    frame["xg_kickoff"] = frame["xg_kickoff"].astype("datetime64[ns]")
    return frame.reset_index(drop=True)
