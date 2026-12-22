"""Detect which TODO(USER) components are implemented, so the pipeline can adapt."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from src.eval.market import devig_closing_odds
from src.eval.metrics import ranked_probability_score
from src.eval.splits import walk_forward_splits
from src.models.dixon_coles_likelihood import dixon_coles_neg_log_likelihood

DIXON_COLES = "dixon_coles_neg_log_likelihood"
SPLITS = "walk_forward_splits"
RPS = "ranked_probability_score"
DEVIG = "devig_closing_odds"


def is_implemented(probe: Callable[[], object]) -> bool:
    """False only for NotImplementedError. Any other error is a bug and propagates."""
    try:
        probe()
    except NotImplementedError:
        return False
    return True


def implemented_components() -> dict[str, bool]:
    """Call each component once on a tiny valid input."""
    one, zero = np.ones(1), np.zeros(1)
    index_0, index_1 = np.zeros(1, dtype=np.int64), np.ones(1, dtype=np.int64)
    kickoff = pd.Series(pd.date_range("2020-01-01", periods=2, freq="7D", tz="UTC"))
    probes: dict[str, Callable[[], object]] = {
        DIXON_COLES: lambda: dixon_coles_neg_log_likelihood(
            np.zeros(7), index_0, index_1, index_1, index_0, one, one, zero, 2, 0.0, 0.5, 1.0
        ),
        SPLITS: lambda: list(walk_forward_splits(kickoff, pd.Series([1, 2]), 1)),
        RPS: lambda: ranked_probability_score(np.array([[0.5, 0.3, 0.2]]), index_0),
        DEVIG: lambda: devig_closing_odds(np.array([[2.0, 3.4, 3.8]])),
    }
    return {name: is_implemented(probe) for name, probe in probes.items()}
