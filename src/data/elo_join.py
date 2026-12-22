"""Attach strictly pre-match Club Elo ratings to fixtures.

rating(team, D) = latest snapshot with effective_date < D
                  + Elo updates from league matches played in [effective_date, D)

The catch-up term covers gaps between published snapshots. It sees league matches
only, so cup and European results enter at the next published snapshot.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict

import numpy as np
import pandas as pd

from src.config import ELO_HOME_ADVANTAGE, ELO_K

Update = tuple[pd.Timestamp, float]


def attach_elo(matches: pd.DataFrame, snapshots: pd.DataFrame) -> pd.DataFrame:
    """Return ``matches`` (sorted by kickoff) with pre-match Elo columns added."""
    histories = {
        team: (list(group["effective_date"]), group["elo"].to_list(), group["elo_source"].to_list())
        for team, group in snapshots.sort_values("effective_date").groupby("team")
    }
    updates: dict[str, list[Update]] = defaultdict(list)
    rows = []
    for match in matches.sort_values("kickoff").itertuples():
        day = local_day(match.kickoff)
        home = _rating(histories.get(match.home_team), updates[match.home_team], day)
        away = _rating(histories.get(match.away_team), updates[match.away_team], day)
        rows.append((match.Index, home[0], away[0], home[1], away[1], home[2], away[2]))
        change = elo_change(home[0], away[0], match.result)
        if np.isfinite(change):
            updates[match.home_team].append((day, change))
            updates[match.away_team].append((day, -change))
    columns = [
        "index", "elo_home", "elo_away", "elo_age_home", "elo_age_away",
        "elo_source_home", "elo_source_away",
    ]  # fmt: skip
    return matches.join(pd.DataFrame(rows, columns=columns).set_index("index"))


def local_day(kickoff: pd.Timestamp) -> pd.Timestamp:
    """Calendar day of a UTC kickoff in UK time, timezone-naive."""
    return kickoff.tz_convert("Europe/London").tz_localize(None).normalize()


def elo_change(home: float, away: float, result: str) -> float:
    """Home team's rating change for one match; the away team's is the negative."""
    expected = 1.0 / (1.0 + 10.0 ** (-(home - away + ELO_HOME_ADVANTAGE) / 400.0))
    return ELO_K * ({"H": 1.0, "D": 0.5, "A": 0.0}[result] - expected)


def _rating(
    history: tuple[list, list, list] | None, updates: list[Update], day: pd.Timestamp
) -> tuple[float, float, str | None]:
    """Pre-match rating, snapshot age in days, and snapshot source."""
    if history is None:
        return np.nan, np.nan, None
    dates, ratings, sources = history
    position = bisect_left(dates, day) - 1  # strictly before match day
    if position < 0:
        return np.nan, np.nan, None
    since = dates[position]
    # Updates are appended in date order, so the window can be found by bisection.
    start, end = (bisect_left(updates, moment, key=lambda update: update[0]) for moment in (since, day))
    catch_up = sum(change for _, change in updates[start:end])
    return ratings[position] + catch_up, float((day - since).days), sources[position]
