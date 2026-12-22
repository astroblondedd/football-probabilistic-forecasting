"""Join results, xG and Elo into one canonical match table without losing rows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.elo_join import attach_elo

KEYS = ["season", "home_team", "away_team"]


@dataclass(frozen=True)
class JoinResult:
    """Canonical table plus every row that did not find a partner."""

    matches: pd.DataFrame
    results_without_xg: pd.DataFrame
    xg_without_results: pd.DataFrame


def build_canonical(
    results: pd.DataFrame, xg: pd.DataFrame, snapshots: pd.DataFrame
) -> JoinResult:
    """Outer-join on (season, home, away), which identifies a league fixture uniquely.

    Every results row is kept. Unmatched rows on either side are returned so the
    audit can report them.
    """
    joined = results.merge(xg, on=KEYS, how="outer", indicator=True)
    xg_only = joined[joined["_merge"] == "right_only"]
    kept = joined[joined["_merge"] != "right_only"].drop(columns="_merge")
    kept = kept.sort_values(["kickoff", "home_team"]).reset_index(drop=True)
    kept[["home_goals", "away_goals"]] = kept[["home_goals", "away_goals"]].astype(int)
    kept["matchweek"] = chronological_matchweek(kept["kickoff"])
    matches = add_closing_odds(attach_elo(kept, snapshots))
    without_xg = matches[matches[["home_xg", "away_xg"]].isna().any(axis=1)]
    return JoinResult(matches, without_xg[KEYS], xg_only[KEYS])


def chronological_matchweek(kickoff: pd.Series) -> pd.Series:
    """Number playing rounds 1, 2, 3... by when they were actually played.

    Rounds are calendar blocks, Friday-Monday and Tuesday-Thursday. A postponed match
    therefore belongs to the week it was played, not its original gameweek.
    """
    local = kickoff.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
    weekday = local.dt.day_of_week
    offset = np.where(weekday.between(1, 3), weekday - 1, (weekday - 4) % 7)
    start = local - pd.to_timedelta(offset, unit="D")
    return start.rank(method="dense").astype(int)


def add_closing_odds(matches: pd.DataFrame) -> pd.DataFrame:
    """Choose one bookmaker per match: Pinnacle if fully quoted, otherwise Bet365."""
    outcomes = ("home", "draw", "away")
    pinnacle = matches[[f"pinnacle_{o}" for o in outcomes]].to_numpy()
    bet365 = matches[[f"bet365_{o}" for o in outcomes]].to_numpy()
    has_pinnacle = np.isfinite(pinnacle).all(axis=1)
    has_bet365 = np.isfinite(bet365).all(axis=1)
    chosen = np.where(has_pinnacle[:, None], pinnacle, bet365)
    chosen = np.where((has_pinnacle | has_bet365)[:, None], chosen, np.nan)
    source = np.select([has_pinnacle, has_bet365], ["pinnacle", "bet365"], default="missing")
    return matches.assign(
        close_home=chosen[:, 0], close_draw=chosen[:, 1], close_away=chosen[:, 2],
        close_source=source,
    )  # fmt: skip
