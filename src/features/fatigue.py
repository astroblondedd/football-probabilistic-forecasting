"""Strictly causal rest and fixture-congestion features (league matches only)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CONGESTION_DAYS, MAX_REST_DAYS


def add_fatigue(table: pd.DataFrame) -> pd.DataFrame:
    """Append ``days_rest`` and ``congestion_14d`` to a sorted team-match table.

    ``days_rest`` is capped at MAX_REST_DAYS, which is also the value for a team's
    first match. ``congestion_14d`` counts earlier matches in the previous 14 days.
    """
    kickoff = table["kickoff"].dt.tz_localize(None)
    previous = kickoff.groupby(table["team"]).shift(1)
    rest = (kickoff - previous) / pd.Timedelta(days=1)
    congestion = np.zeros(len(table))
    for rows in table.groupby("team").indices.values():
        times = kickoff.to_numpy()[rows]
        window_start = times - np.timedelta64(CONGESTION_DAYS, "D")
        congestion[rows] = np.arange(len(rows)) - np.searchsorted(times, window_start)
    return table.assign(
        days_rest=rest.fillna(MAX_REST_DAYS).clip(upper=MAX_REST_DAYS),
        congestion_14d=congestion,
    )
