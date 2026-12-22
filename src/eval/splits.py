"""The walk-forward splitter."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from numpy.typing import NDArray

Split = tuple[NDArray[np.int64], NDArray[np.int64]]


def walk_forward_splits(
    kickoff: pd.Series,
    matchweek: pd.Series,
    min_train_matchweeks: int,
) -> Iterator[Split]:
    r"""Yield expanding-window ``(train_idx, test_idx)`` pairs, one per matchweek.

    Specification. Let ``W_1 < W_2 < ... < W_K`` be the sorted distinct matchweek
    labels and ``B = min_train_matchweeks`` the burn-in. For each ``k = B+1 .. K``::

        test_k   = { m : matchweek_m == W_k }
        cutoff_k = min{ kickoff_m : m in test_k }
        train_k  = { m : kickoff_m < cutoff_k }          (strict inequality)

    Training membership depends on KICKOFF, not on the label. A match labelled week 7
    but postponed to April must not be used to train a week 8 forecast.

    Args:
        kickoff: Timezone-aware kickoff times. Any row order, any index.
        matchweek: Integer matchweek labels aligned with ``kickoff``. Labels are
            comparable but need not be contiguous.
        min_train_matchweeks: Burn-in B, ``>= 1``. These weeks are never tested.

    Yields:
        ``(train_idx, test_idx)``: POSITIONAL integer arrays (for ``.iloc`` and NumPy),
        each sorted ascending, in increasing matchweek order.

    Raises:
        ValueError: if lengths differ, ``min_train_matchweeks < 1``, or ``kickoff``
            contains NaT.

    Edge cases:
        * Fewer than ``B + 1`` distinct weeks: yield nothing.
        * Matches kicking off exactly at the cutoff are NOT in the training set.
        * Matches in the test week that start after the cutoff are test rows only,
          even though earlier matches of that week have finished.
        * Input may be unsorted, and the index may be non-default or duplicated.
        * Skip a fold whose training set would be empty.
    """
    if len(kickoff) != len(matchweek):
        raise ValueError("kickoff and matchweek must have the same length")
    if min_train_matchweeks < 1:
        raise ValueError("min_train_matchweeks must be at least 1")
    if kickoff.isna().any():
        raise ValueError("kickoff contains missing times")
    # A separate generator, so that invalid input raises here and not at the first iteration.
    return _folds(kickoff.reset_index(drop=True), matchweek.to_numpy(), min_train_matchweeks)


def _folds(kickoff: pd.Series, matchweek: NDArray[np.int64], burn_in: int) -> Iterator[Split]:
    for week in np.unique(matchweek)[burn_in:]:
        test = np.flatnonzero(matchweek == week)
        train = np.flatnonzero(kickoff < kickoff.iloc[test].min())
        if len(train):
            yield train, test
