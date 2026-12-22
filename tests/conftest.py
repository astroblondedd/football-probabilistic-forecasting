"""Shared synthetic season used by the pipeline tests (no network, no cached data)."""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from src.data.canonical import build_canonical

TEAMS = ["Arsenal", "Chelsea", "Everton", "Fulham", "Leeds", "Liverpool"]


def make_sources(n_seasons: int = 3, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Results, xG and weekly Elo snapshots for a small synthetic league."""
    rng = np.random.default_rng(seed)
    rows = []
    for season in range(2019, 2019 + n_seasons):
        fixtures = rng.permutation(np.array(list(permutations(TEAMS, 2))))
        for number, (home, away) in enumerate(fixtures):
            day = pd.Timestamp(f"{season}-08-10 14:00", tz="UTC") + pd.Timedelta(days=7 * number)
            rows.append((season, day, home, away, rng.poisson(1.6), rng.poisson(1.2)))
    columns = ["season", "kickoff", "home_team", "away_team", "home_goals", "away_goals"]
    results = pd.DataFrame(rows, columns=columns)
    results["kickoff"] = results["kickoff"].astype("datetime64[ns, UTC]")
    sign = np.sign(results["home_goals"] - results["away_goals"])
    results["result"] = sign.map({1: "H", 0: "D", -1: "A"})
    for book in ("pinnacle", "bet365"):
        results[[f"{book}_home", f"{book}_draw", f"{book}_away"]] = [2.0, 3.4, 3.9]

    xg = results[["season", "home_team", "away_team"]].copy()
    xg["home_xg"] = rng.gamma(4, 0.4, len(xg))
    xg["away_xg"] = rng.gamma(4, 0.3, len(xg))
    xg["xg_home_goals"], xg["xg_away_goals"] = results["home_goals"], results["away_goals"]
    xg["xg_kickoff"] = results["kickoff"].dt.tz_localize(None)
    xg["xg_source"] = "synthetic"

    dates = pd.date_range("2019-07-01", results["kickoff"].max().tz_localize(None), freq="7D")
    snapshots = pd.DataFrame(
        [(team, date, 1700.0 + 30 * i + rng.normal(0, 5), "synthetic")
         for i, team in enumerate(TEAMS) for date in dates],
        columns=["team", "effective_date", "elo", "elo_source"],
    )  # fmt: skip
    return results, xg, snapshots


@pytest.fixture
def sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return make_sources()


@pytest.fixture
def matches(sources) -> pd.DataFrame:
    return build_canonical(*sources).matches
