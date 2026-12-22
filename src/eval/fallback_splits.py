"""TEMPORARY splitter used until ``walk_forward_splits`` is implemented.

Coarse but still strictly chronological: train on all earlier seasons, predict one whole
season. Models are refitted once a year instead of every matchweek, so expect slightly
worse scores than with the real splitter.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from src.eval.splits import Split


def season_block_splits(season: pd.Series) -> Iterator[Split]:
    values = season.to_numpy()
    for current in np.unique(values)[1:]:
        yield np.flatnonzero(values < current), np.flatnonzero(values == current)
