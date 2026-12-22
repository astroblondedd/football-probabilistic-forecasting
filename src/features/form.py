"""Strictly causal exponentially weighted form.

For a match at time t, a team's form uses only its own matches with an earlier
kickoff, at most the last N of them, weighted (1 - alpha)^age with
alpha = 2 / (N + 1). The average is shrunk towards the league mean of all matches on
earlier dates, so a team with little or no history still gets a finite value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FORM_MAX_AGE_DAYS, FORM_PRIOR_WEIGHT

METRICS = ("xg_for", "xg_against", "goals_for", "goals_against", "points")
# Used only on the first date in the data, before any league average exists.
COLD_START = {
    "xg_for": 1.4, "xg_against": 1.4, "goals_for": 1.4, "goals_against": 1.4, "points": 1.35,
}  # fmt: skip


def team_match_table(matches: pd.DataFrame) -> pd.DataFrame:
    """Two rows per match, one from each team's perspective."""
    points = {"home": {"H": 3, "D": 1, "A": 0}, "away": {"H": 0, "D": 1, "A": 3}}
    frames = []
    for side, other in (("home", "away"), ("away", "home")):
        frames.append(
            pd.DataFrame(
                {
                    "match_index": matches.index,
                    "side": side,
                    "team": matches[f"{side}_team"],
                    "kickoff": matches["kickoff"],
                    "xg_for": matches[f"{side}_xg"],
                    "xg_against": matches[f"{other}_xg"],
                    "goals_for": matches[f"{side}_goals"].astype(float),
                    "goals_against": matches[f"{other}_goals"].astype(float),
                    "points": matches["result"].map(points[side]).astype(float),
                }
            )
        )
    table = pd.concat(frames, ignore_index=True)
    return table.sort_values(["kickoff", "match_index", "side"]).reset_index(drop=True)


def league_prior(table: pd.DataFrame) -> pd.DataFrame:
    """Expanding league mean per metric over all matches on strictly earlier dates."""
    dates = table["kickoff"].dt.normalize()
    daily = table.groupby(dates)[list(METRICS)].agg(["sum", "count"])
    before = daily.cumsum().shift(1)
    means = pd.DataFrame({m: before[(m, "sum")] / before[(m, "count")] for m in METRICS})
    return means.fillna(COLD_START).reindex(dates).set_axis(table.index)


def add_form(table: pd.DataFrame, windows: tuple[int, ...]) -> pd.DataFrame:
    """Append ``form{N}_{metric}`` columns for every window and metric."""
    prior = league_prior(table).to_numpy()
    values = table[list(METRICS)].to_numpy()
    kickoff = table["kickoff"].dt.tz_localize(None).to_numpy()
    output = {window: np.empty_like(values) for window in windows}
    for rows in table.groupby("team").indices.values():
        for window in windows:
            output[window][rows] = _team_form(values[rows], prior[rows], kickoff[rows], window)
    columns = [f"form{window}_{metric}" for window in windows for metric in METRICS]
    stacked = np.hstack([output[window] for window in windows])
    return table.join(pd.DataFrame(stacked, index=table.index, columns=columns))


def _team_form(
    values: np.ndarray, prior: np.ndarray, kickoff: np.ndarray, window: int
) -> np.ndarray:
    """Form before each of one team's matches, given in chronological order."""
    decay = 1.0 - 2.0 / (window + 1.0)
    max_age = np.timedelta64(FORM_MAX_AGE_DAYS, "D")
    form = np.empty_like(values)
    for i in range(len(values)):
        first = max(0, i - window)
        past = values[first:i]
        recent = kickoff[i] - kickoff[first:i] <= max_age
        weights = decay ** np.arange(len(past) - 1, -1, -1) * recent
        usable = np.isfinite(past)
        weight = weights[:, None] * usable
        total = (weight * np.where(usable, past, 0.0)).sum(axis=0)
        form[i] = (total + FORM_PRIOR_WEIGHT * prior[i]) / (weight.sum(axis=0) + FORM_PRIOR_WEIGHT)
    return form
