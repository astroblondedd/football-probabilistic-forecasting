"""Historical Club Elo snapshots.

Primary: api.clubelo.com. When it is down, two archives of values published at the
time are combined: a semi-monthly one and a daily one.

Two tempting sources are deliberately NOT used:

* ``clubelo.com/<old date>`` returns HTTP 200 but silently shows *today's* ratings,
  which would leak the future into every historical match.
* The history embedded in ``clubelo.com/<club>`` has been recomputed retroactively
  and differs from what was published at the time.

``effective_date`` is the first day a rating applied: it reflects matches played
strictly before that date.
"""

from __future__ import annotations

import io
import logging

import pandas as pd

from src.config import RAW_DIR
from src.data.fetch import SourceUnavailable, fetch_bytes, record_source, write_atomic
from src.data.teams import CLUBELO_TO_CANONICAL, to_canonical

LOGGER = logging.getLogger(__name__)
API_URL = "http://api.clubelo.com/{club}"
ARCHIVE_URL = (
    "https://raw.githubusercontent.com/xgabora/"
    "Club-Football-Match-Data-2000-2025/main/data/EloRatings.csv"
)
MIRROR_URL = (
    "https://github.com/tonyelhabr/club-rankings/releases/download/"
    "club-rankings/clubelo-club-rankings.csv"
)
# From mid-June 2025 the archive stops tracking Club Elo: it holds two conflicting
# Nottingham Forest series and drifts from the daily mirror by up to 74 points.
ARCHIVE_VALID_UNTIL = pd.Timestamp("2025-06-01")
API_NAMES = {"Nott'm Forest": "Forest"}
COLUMNS = ["team", "effective_date", "elo", "elo_source"]


def load_elo_snapshots(teams: set[str], refresh: bool = False) -> pd.DataFrame:
    """Club Elo snapshots for ``teams``, sorted by team and date."""
    path = RAW_DIR / "clubelo" / "snapshots.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["effective_date"])
    snapshots, note = _download_snapshots(teams)
    write_atomic(path, snapshots.to_csv(index=False).encode("utf-8"))
    record_source("elo", "; ".join(sorted(snapshots["elo_source"].unique())), note)
    return snapshots


def _download_snapshots(teams: set[str]) -> tuple[pd.DataFrame, str]:
    try:
        return _tidy(_from_api(teams), teams), "primary source"
    except SourceUnavailable as error:
        LOGGER.warning("Club Elo API unavailable (%s); using archives.", error)
        archive = parse_archive(pd.read_csv(io.BytesIO(fetch_bytes(ARCHIVE_URL))))
        mirror = parse_mirror(pd.read_csv(io.BytesIO(fetch_bytes(MIRROR_URL)), low_memory=False))
        note = f"API failed: {error}"
        return _tidy(pd.concat([archive, mirror]), teams), note


def _from_api(teams: set[str]) -> pd.DataFrame:
    frames = []
    for team in sorted(teams):
        url = API_URL.format(club=API_NAMES.get(team, team).replace(" ", ""))
        history = pd.read_csv(io.BytesIO(fetch_bytes(url)))
        if history.empty:
            raise SourceUnavailable(f"{url}: empty history")
        frames.append(parse_mirror(history.assign(Country="ENG"), "clubelo_api"))
    return pd.concat(frames)


def parse_archive(raw: pd.DataFrame) -> pd.DataFrame:
    english = raw[raw["country"] == "ENG"]
    frame = pd.DataFrame(
        {
            "team": english["club"],
            "effective_date": pd.to_datetime(english["date"]),
            "elo": english["elo"].astype(float),
            "elo_source": "clubelo_semimonthly_archive",
        }
    )
    return frame[frame["effective_date"] <= ARCHIVE_VALID_UNTIL]


def parse_mirror(raw: pd.DataFrame, source: str = "clubelo_daily_mirror") -> pd.DataFrame:
    """Use ``From`` (when the rating took effect), not the scrape date."""
    english = raw[raw["Country"] == "ENG"]
    if "updated_at" in english:
        english = settled_ratings(english)
    return pd.DataFrame(
        {
            "team": english["Club"],
            "effective_date": pd.to_datetime(english["From"]),
            "elo": english["Elo"].astype(float),
            "elo_source": source,
        }
    )


def settled_ratings(scrapes: pd.DataFrame) -> pd.DataFrame:
    """One rating per club and period: the last value that was published at the time.

    On the morning after a match Club Elo first lists the OLD rating under the new date and
    corrects it a day or two later. Keeping the first value would leave every rating one match
    behind. A period ends on the day of the club's next match, so its last value reflects
    earlier matches only. Rows fetched later on behalf of a past day were not public then, so
    they are left out; the semi-monthly archive covers those weeks.
    """
    scraped = pd.to_datetime(scrapes["updated_at"])
    backfilled = scraped.dt.normalize() - pd.to_datetime(scrapes["date"]) > pd.Timedelta(days=1)
    if backfilled.any():
        LOGGER.info("%d Elo rows were fetched after the fact and left out", backfilled.sum())
    on_time = scrapes[~backfilled].assign(scraped=scraped)
    return on_time.sort_values("scraped").drop_duplicates(["Club", "From"], keep="last")


def _tidy(snapshots: pd.DataFrame, teams: set[str]) -> pd.DataFrame:
    """Keep relevant teams; where archives overlap on a date, prefer the daily mirror."""
    snapshots = snapshots.assign(team=to_canonical(snapshots["team"], CLUBELO_TO_CANONICAL))
    kept = snapshots[snapshots["team"].isin(teams)]
    # "clubelo_daily_mirror" sorts before "clubelo_semimonthly_archive"
    kept = kept.sort_values(["team", "effective_date", "elo_source"])
    return kept.drop_duplicates(["team", "effective_date"])[COLUMNS].reset_index(drop=True)
