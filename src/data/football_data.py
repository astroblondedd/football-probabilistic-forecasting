"""Football-Data.co.uk: results and closing 1X2 odds."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RAW_DIR
from src.data.fetch import cached_download, record_source

LOGGER = logging.getLogger(__name__)
URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
ODDS_COLUMNS = {
    "PSCH": "pinnacle_home", "PSCD": "pinnacle_draw", "PSCA": "pinnacle_away",
    "B365CH": "bet365_home", "B365CD": "bet365_draw", "B365CA": "bet365_away",
}  # fmt: skip
RENAME = {
    "HomeTeam": "home_team", "AwayTeam": "away_team",
    "FTHG": "home_goals", "FTAG": "away_goals", "FTR": "result",
}  # fmt: skip


def season_code(season: int) -> str:
    return f"{season % 100:02d}{(season + 1) % 100:02d}"


def load_results(seasons: tuple[int, ...], refresh: bool = False) -> pd.DataFrame:
    """Load every fixture row for the requested seasons."""
    frames = []
    for season in seasons:
        code = season_code(season)
        path = RAW_DIR / "football_data" / f"E0_{code}.csv"
        cached_download(URL.format(code=code), path, refresh)
        frames.append(parse_results(path, season))
    record_source("results_and_odds", "Football-Data.co.uk", "primary source")
    return pd.concat(frames, ignore_index=True)


def parse_results(path: Path, season: int) -> pd.DataFrame:
    """Normalise one season file. Only fully blank trailing lines are removed."""
    raw = pd.read_csv(path, encoding="utf-8-sig").dropna(how="all")
    absent = [column for column in ODDS_COLUMNS if column not in raw]
    if absent:  # Pinnacle columns disappeared in 2026-27
        LOGGER.warning("%s has no %s columns; those odds stay empty.", path.name, ", ".join(absent))
        raw = raw.reindex(columns=[*raw.columns, *absent])
    wanted = ["Date", "Time", *RENAME, *ODDS_COLUMNS]
    frame = raw[wanted].rename(columns=RENAME | ODDS_COLUMNS)
    frame["season"] = season
    frame["kickoff"] = parse_kickoff(frame["Date"], frame["Time"])
    odds = list(ODDS_COLUMNS.values())
    frame[odds] = frame[odds].apply(pd.to_numeric, errors="coerce")
    frame[odds] = frame[odds].where(frame[odds] > 1.0, np.nan)
    return frame[["season", "kickoff", *RENAME.values(), *odds]]


def parse_kickoff(date: pd.Series, time: pd.Series) -> pd.Series:
    """Football-Data kickoffs are UK local time; return UTC."""
    local = pd.to_datetime(date + " " + time, format="%d/%m/%Y %H:%M")
    return local.dt.tz_localize("Europe/London").dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
