"""Starting Elo for newly promoted clubs.

A promoted club's last published rating can be months old. It is shrunk towards the average
rating with which earlier promoted clubs entered the league. A club with no rating at all
starts at that average, so no fixture is ever unpriceable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import PROMOTED_RATING_WEIGHT, PROMOTED_STALE_DAYS
from src.data.elo_join import local_day

ASSUMED = "promoted_prior"


def promoted_prior(rated: pd.DataFrame, before_season: int) -> float:
    """Mean pre-match Elo in the first league match of every club promoted earlier.

    ``rated`` needs elo_home and elo_away. Only seasons before ``before_season`` count.
    """
    sides = [
        rated[["season", "kickoff", f"{side}_team", f"elo_{side}"]].set_axis(
            ["season", "kickoff", "team", "elo"], axis=1
        )
        for side in ("home", "away")
    ]
    long = pd.concat(sides).sort_values("kickoff")
    long = long[long["season"] < before_season]
    debuts = long.drop_duplicates(["season", "team"])
    members = {season: set(group["team"]) for season, group in debuts.groupby("season")}
    promoted = [
        row.elo for row in debuts.itertuples()
        if row.season - 1 in members and row.team not in members[row.season - 1]
    ]  # fmt: skip
    if promoted:
        return float(np.nanmean(promoted))
    return float(debuts["elo"].nsmallest(3).mean())  # a single season of history


def shrink(last_rating: float | None, prior: float) -> float:
    if last_rating is None or not np.isfinite(last_rating):
        return prior
    return prior + PROMOTED_RATING_WEIGHT * (last_rating - prior)


def add_promoted_ratings(
    snapshots: pd.DataFrame, clubs: pd.DataFrame, previous_clubs: set[str], prior: float
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Insert a starting rating the day before each promoted club's first match.

    ``clubs`` has columns team and first_kickoff. Clubs that stayed up, and promoted clubs
    with a fresh published rating, are left alone. Returns the snapshots and a note per club.
    """
    rows, notes = [], {}
    for club in clubs[~clubs["team"].isin(previous_clubs)].itertuples():
        start = local_day(club.first_kickoff) - pd.Timedelta(days=1)
        known = snapshots[(snapshots["team"] == club.team) & (snapshots["effective_date"] <= start)]
        last = known.loc[known["effective_date"].idxmax()] if len(known) else None
        if last is not None and (start - last["effective_date"]).days <= PROMOTED_STALE_DAYS:
            continue
        rows.append((club.team, start, shrink(None if last is None else last["elo"], prior), ASSUMED))
        notes[club.team] = (
            f"{club.team} had no Club Elo rating, so the season started from the average promoted club."
            if last is None
            else f"{club.team}'s last Club Elo rating before promotion ({last['effective_date']:%b %Y}) "
            "was shrunk halfway towards the average promoted club."
        )
    if not rows:
        return snapshots, notes
    added = pd.DataFrame(rows, columns=["team", "effective_date", "elo", "elo_source"])
    kept = snapshots.merge(added[["team", "effective_date"]], how="left", indicator=True)
    kept = kept[kept["_merge"] == "left_only"].drop(columns="_merge")
    return pd.concat([kept, added], ignore_index=True), notes
